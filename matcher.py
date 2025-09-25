from MyUtils import *
from mpAI.common import *
from mpAI.common.utils.sliding_window import SlidingWindow
import torch
from eloftr import LoFTR, opt_default_cfg, reparameter
import time

class EfficientLoftr:
    def __init__(self, inpsz):
        curdir = os.path.dirname(os.path.abspath(__file__))
        matcher = LoFTR(config=opt_default_cfg)
        matcher.load_state_dict(torch.load(os.path.join(curdir, 'eloftr', 'eloftr.pth')))
        matcher = reparameter(matcher)
        self.fwd = matcher.eval().cuda()
        self.inpsz = inpsz

    def _preproc_img(self, bgr_A, bgr_B):
        sz = max(bgr_A.shape[0], bgr_B.shape[0], bgr_A.shape[1], bgr_B.shape[1])
        def _copymake(bgr):
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            canvas = cv2.copyMakeBorder(gray, 0, sz-h, 0, sz-w, cv2.BORDER_REPLICATE)
            if sz != self.inpsz:
                canvas = cv2.resize(canvas, (self.inpsz, self.inpsz))
            return torch.from_numpy(canvas)[None][None].cuda() / 255.
        return _copymake(bgr_A), _copymake(bgr_B), self.inpsz / sz

    def match(self, bgr_A, bgr_B, conf_thresh=0, show=False):
        ''' bgr_A, bgr_B 需要处于相同的mpp下 '''
        inp_A, inp_B, scale = self._preproc_img(bgr_A, bgr_B)
        batch = {'image0': inp_A, 'image1': inp_B}

        with torch.inference_mode():
            self.fwd(batch)
            mconf = batch['mconf']
            if len(mconf) == 0:
                return None

            mconf = mconf.cpu().numpy()
            mconf = (mconf - min(20.0, mconf.min())) / (max(30.0, mconf.max()) - min(20.0, mconf.min()))
            mkpts0 = batch['mkpts0_f'][mconf >= conf_thresh].cpu().numpy()
            mkpts1 = batch['mkpts1_f'][mconf >= conf_thresh].cpu().numpy()
            mconf = mconf[mconf >= conf_thresh]

            mkpts0 = mkpts0 / scale
            mkpts1 = mkpts1 / scale
            if show:
                self.show_match_affine(bgr_A, mkpts0, bgr_B, mkpts1)
            return mkpts0, mkpts1, mconf

    def show_match_affine(self, bgr_A, pts_A, bgr_B, pts_B):
        pts_A, pts_B = np.int32(pts_A), np.int32(pts_B)
        H = max(bgr_A.shape[0], bgr_B.shape[0])
        bd = 10
        W = bgr_A.shape[1] + bd + bgr_B.shape[1]
        canvas = np.zeros((H, W, 3), 'u1')
        canvas[:bgr_A.shape[0], :bgr_A.shape[1]] = bgr_A
        canvas[:bgr_B.shape[0], bgr_A.shape[1]+bd:] = bgr_B

        for i in range(len(pts_A)):
            cv2.line(canvas, tuple(pts_A[i]), tuple(pts_B[i]+(bgr_A.shape[1]+bd,0)),
                     [np.random.randint(256) for _ in range(3)], 1)

        M, _ = cv2.estimateAffine2D(pts_A, pts_B)
        A = cv2.warpAffine(bgr_A, M, (bgr_B.shape[1], bgr_B.shape[0]))
        merge = np.float32(A)*0.5 + np.float32(bgr_B)*0.5

        cvshow('match', canvas, 1)
        cvshow('merge', np.uint8(np.minimum(merge, 255)))

    def release(self):
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, trackback):
        self.release()


@njit
def _check_windows_in_B_W1(mask, windows, winsz):
    oup = np.zeros(windows.shape[:2], 'u1')
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            if mask[i,j]:
                oup[i//winsz, j//winsz] = 1
    return oup

@njit
def _check_pts_in_B_W1(mask, pts):
    oup = np.zeros((len(pts),), 'u1')
    for i in range(len(pts)):
        x, y = pts[i]
        if y < mask.shape[0] and x < mask.shape[1] and mask[y,x]:
            oup[i] = 1
    return oup

@njit
def _split_pts(pts, ltrb):
    l, t, r, b = ltrb
    within_idx, out_idx = [], []
    for i in range(len(pts)):
        x, y = pts[i]
        if x > l and x < r and y > t and y < b:
            within_idx.append(i)
        else:
            out_idx.append(i)
    return within_idx, out_idx

class CommonMatcher:
    def __init__(self, match_inpsz=768, match_thresh=0, show=False):
        self._match_inpsz = match_inpsz
        self._match_thresh = match_thresh
        self._show = show
        self._model = EfficientLoftr(self._match_inpsz)

    def _match_2img(self, data_A, data_B):
        '''
        Args:
            data_A: dict, {'imgpath': '', 'id': '', 'B_W1': []}
            data_B:
        '''
        work_mpp = 10
        def _read_img(mpimg):
            h, w = mpimg.shape[:2]
            scale = mpimg.mpp/work_mpp
            return mpimg.read_rect((0,0,w,h), scale, border_type=cv2.BORDER_REPLICATE), scale

        bgr_A, scale_A = _read_img(data_A['mpimg'])
        bgr_B, scale_B = _read_img(data_B['mpimg'])

        best_score, best_pts = 0, None
        match_times = []
        for rot in [0, 180]:
            M = cv2.getRotationMatrix2D((bgr_B.shape[1]/2, bgr_B.shape[0]/2), rot, 1)
            bgr_B_ = cv2.warpAffine(bgr_B, M, (bgr_B.shape[1], bgr_B.shape[0]))
            start_time = time.time()
            match_res = self._model.match(
                bgr_A, bgr_B_, self._match_thresh, self._show)
            match_time = time.time() - start_time
            match_times.append(match_time)
            if match_res is None:
                continue

            pts_A, pts_B, _ = match_res
            score = len(pts_A)
            if score > best_score:
                best_score = score
                pts_B = cv2.transform(pts_B[None], cv2.invertAffineTransform(M))[0]
                best_pts = (pts_A, pts_B)
        
        if match_times:
            avg_time = sum(match_times) / len(match_times)
            print(f"平均匹配时间: {avg_time:.4f} 秒 (共 {len(match_times)} 次匹配)")
            
        if best_score == 0:
            return None
        pts_A, pts_B = best_pts
        return pts_A/scale_A, pts_B/scale_B

    def _show_windows(self, data_A, windows):
        if self._show:
            work_mpp = 5
            scale = data_A['mpimg'].mpp / work_mpp
            bgr = data_A['mpimg'].read(scale=scale)
            for win in windows.reshape(-1,4):
                l, t, r, b = [round(x*scale) for x in win]
                cv2.rectangle(bgr, (l,t), (r,b), (0,255,0), 2)
            cvshow('', bgr)

    def _get_grid_M(self, data_A, pts_A, data_B, pts_B, patch_sz):
        global_M = cv2.estimateAffine2D(pts_A, pts_B, method=cv2.LMEDS)[0]
        if global_M is None:
            return None
        windows = SlidingWindow.normal_method(
            data_A['mpimg'].shape[:2], (patch_sz, patch_sz), (0,0), within_img=False)
        self._show_windows(data_A, windows)

        M_grid = np.zeros(windows.shape[:2], 'u1')
        M_list = [global_M]
        work_mpp = 5
        scale = data_A['mpimg'].mpp / work_mpp
        patch_sz_scale = round(patch_sz * scale)
        pts_A_scale = np.round(np.int32(pts_A * scale))
        h, w = [round(x*scale) for x in data_A['mpimg'].shape[:2]]
        for i, sp in enumerate(data_A.get('B_W1', [])):
            canvas = np.zeros((h,w), 'u1')
            parse_shape(sp).scale(scale).draw_on(canvas)

            windows_in = _check_windows_in_B_W1(canvas, windows, patch_sz_scale)
            M_grid[windows_in > 0] = i+1
            pts_in = _check_pts_in_B_W1(canvas, pts_A_scale)
            M = None
            if np.sum(pts_in) > 10:
                M = cv2.estimateAffine2D(pts_A[pts_in>0], pts_B[pts_in>0], method=cv2.LMEDS)[0]
            if M is None:
                M_list.append(global_M)
            else:
                M_list.append(M)

        return {
            'patch_sz': patch_sz,
            'window_rows_cols': windows.shape[:2],
            'M_grid': M_grid, 'M_list': [x.tolist() for x in M_list]
        }

    # def _get_pts_index_in(self, pts, ltrb, min_n=100):
    #     oup, left = _split_pts(pts, ltrb)
    #     l, t, r, b = ltrb
    #
    #     if len(oup) < min_n:
    #         dist = np.sum(np.square(pts[left]-((l+r)/2,(t+b)/2)), axis=1)
    #         sort_idx = np.argsort(dist)
    #         for i in range(min(len(left), min_n-len(oup))):
    #             oup.append(sort_idx[i])
    #     return oup
    #
    # def _get_grid_M(self, data_A, pts_A, data_B, pts_B, patch_sz):
    #     global_M = cv2.estimateAffine2D(pts_A, pts_B, method=cv2.LMEDS)[0]
    #     windows = SlidingWindow.normal_method(
    #         data_A['mpimg'].shape[:2], (patch_sz, patch_sz), (0,0), within_img=False)
    #     self._show_windows(data_A, windows)
    #
    #     M_grid = np.zeros(windows.shape[:2], 'u2')
    #     M_list = [global_M]
    #
    #     if data_A.get('B_W1', []):
    #         afi = AFixedInterCalc(parse_shape_list(data_A.get('B_W1', [])))
    #
    #         for row in range(windows.shape[0]):
    #             for col in range(windows.shape[1]):
    #                 l,t,r,b = windows[row,col]
    #                 if afi.calc_iou(M_rectangle('', (l,t,r-l,b-t))) < 0.01:
    #                     continue
    #
    #                 in_idx = self._get_pts_index_in(pts_A, (l,t,r,b))
    #                 M = cv2.estimateAffine2D(pts_A[in_idx], pts_B[in_idx])[0]
    #                 # M = cv2.estimateAffine2D(pts_A[in_idx], pts_B[in_idx], method=cv2.LMEDS)[0]
    #                 M_list.append(M)
    #                 M_grid[row,col] = len(M_list)-1
    #
    #     return {
    #         'patch_sz': patch_sz,
    #         'window_rows_cols': windows.shape[:2],
    #         'M_grid': M_grid, 'M_list': [x.tolist() for x in M_list]
    #     }

    def match_imglist(self, data_list):
        '''
        Args:
            data_list: list,
        Returns:
            {
                "id_a, id_b": {
                    "patch_sz": 分块大小,
                    "window_rows_cols": 分块行列数,
                    "M_grid": 每块的M的序号,
                    "M_list": M列表
                }
            }
        '''
        data_list = deepcopy(data_list)
        for data in data_list:
            data['mpimg'] = MpImage(data['imgpath'])
        patch_sz_at_mpp1 = 384

        match_res = {}
        for i in range(len(data_list)-1):
            data_A = data_list[i]
            for j in range(i+1, len(data_list)):
                data_B = data_list[j]
                res = self._match_2img(data_A, data_B)
                if res is None:
                    match_res[i,j] = match_res[j,i] = None
                else:
                    pts_A, pts_B = res
                    patch_sz = round(patch_sz_at_mpp1 / data_A['mpimg'].mpp)
                    match_res[i,j] = self._get_grid_M(data_A, pts_A, data_B, pts_B, patch_sz)

                    patch_sz = round(patch_sz_at_mpp1 / data_B['mpimg'].mpp)
                    match_res[j,i] = self._get_grid_M(data_B, pts_B, data_A, pts_A, patch_sz)

        return {f'{data_list[i]["id"]},{data_list[j]["id"]}': v
                for (i,j), v in match_res.items()}

    @classmethod
    def get_proj_M(cls, pt, proj_cfg):
        if proj_cfg is None:
            return None
        x, y = pt
        win_i, win_j = int(y/proj_cfg['patch_sz']), int(x/proj_cfg['patch_sz'])
        win_rows, win_cols = proj_cfg['window_rows_cols']
        win_i = max(0, min(win_i, win_rows-1))
        win_j = max(0, min(win_j, win_cols-1))
        M_idx = np.asarray(proj_cfg['M_grid'])[win_i, win_j]
        return proj_cfg['M_list'][M_idx]

    @classmethod
    def proj_pt(cls, pt, proj_cfg):
        x, y = pt
        M = cls.get_proj_M(pt, proj_cfg)
        if M is None:
            return x, y
        return x*M[0][0]+y*M[0][1]+M[0][2], x*M[1][0]+y*M[1][1]+M[1][2]


def demo(data_list, match_res):
    winsz = 768
    highres = {data['id']: np.zeros((winsz,winsz,3), 'u1') for data in data_list}

    for data in data_list:
        mpimg = MpImage(data['imgpath'])
        data['mpimg'] = mpimg
        thumb_scale = 1024 / max(mpimg.shape[:2])
        thumb = mpimg.read(scale=thumb_scale)
        data['thumb_scale'] = thumb_scale
        cv2.namedWindow(f'{data["id"]}_thumb', cv2.WINDOW_AUTOSIZE)
        cv2.resizeWindow(f'{data["id"]}_thumb', thumb.shape[1], thumb.shape[0])
        cvshow(f'{data["id"]}_thumb', thumb, 1)
        cvshow(f'{data["id"]}_highres', highres[data['id']], 1)

    def _make_event(d):
        def mouse_move_event(event, x, y, flags, param):
            x, y = x / d['thumb_scale'], y / d['thumb_scale']
            for data in data_list:
                if d['id'] != data['id']:
                    match_cfg = match_res[f'{d["id"]},{data["id"]}']
                    if match_cfg is not None:
                        x_proj, y_proj = CommonMatcher.proj_pt((x,y), match_cfg)
                else:
                    x_proj, y_proj = x, y
                l, t = round(x_proj-winsz//2), round(y_proj-winsz//2)
                highres[data['id']] = data['mpimg'].read_rect((l,t,l+winsz,t+winsz))
        return mouse_move_event

    for data in data_list:
        cv2.setMouseCallback(f'{data["id"]}_thumb', _make_event(data))

    while True:
        for data in data_list:
            cvshow(f'{data["id"]}_highres', highres[data['id']], 1)
        k = cv2.waitKey(1)
        if k == ord('q'):
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('src')
    args = parser.parse_args()

    data_list = []
    for img in get_spec_files(args.src):
        data_list.append({'imgpath': img,
                          'B_W1': json_load(opj(change_ext(img, '.json'), 'KS.json')),
                          'id': KeyFunc.nameonly(img)})
        print(img)

    tm = Timer()
    M = CommonMatcher(match_inpsz=768, match_thresh=0, show=True)
    tm.toc('load')
    match_res = M.match_imglist(data_list)
    tm.toc('run')

    demo(data_list, match_res)
