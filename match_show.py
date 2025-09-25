from RDD.RDD import build
from RDD.RDD_helper import RDD_helper
from matplotlib import pyplot as plt
from time import time
import cv2
import os
import numpy as np
from skimage import exposure, color as skcolor, draw



RDD_model = build(weights='./weights/RDD-v2.pth')
RDD_model.eval()
RDD = RDD_helper(RDD_model)

def draw_matches(ref_points, dst_points, img0, img1):
    
    # Prepare keypoints and matches for drawMatches function
    keypoints0 = [cv2.KeyPoint(p[0], p[1], 1000) for p in ref_points]
    keypoints1 = [cv2.KeyPoint(p[0], p[1], 1000) for p in dst_points]
    matches = [cv2.DMatch(i,i,0) for i in range(len(ref_points))]

    # Draw inlier matches
    img_matches = cv2.drawMatches(img0, keypoints0, img1, keypoints1, matches, None,
                                  matchColor=(0, 255, 0), flags=2)

    return img_matches


def draw_points(points, img):
    for p in points:
        cv2.circle(img, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)
        
    return img


base_path = "/home/xuanyu/palgo/EfficientLoFTR-main/result/hard"

# 修正图像对路径
image_pairs = [
    ("MP_H_1_1_K2023_20250327_HE_RRB-21835_S1_S0.png",
     "MP_H_1_1_K2023_20250327_PAS_RRB-21835_S0_S0.png"),
    
    ("MP_H_1_1_K2023_20250327_HE_RRB-21835_S1_S0.png",
     "MP_H_1_1_K2023_20250327_PASM_RRB-21835_S0_S0.png"),
    
    ("K2023-1622-Masson_S0_S0.png",
     "K2023-1622-PAS_S0_S0.png"),
    
    ("MP_H_1_1_K2023_20250327_PAS_RRB-21835_S0_S0.png",
     "MP_H_1_1_K2023_20250327_PASM_RRB-21835_S0_S0.png"),
    
    ("MP_H_1_1_K2023_20250327_MASSON_RRB-21882_S0_S0.png",
     "MP_H_1_1_K2023_20250327_PASM_RRB-21882_S0_S0.png"),
    
    ("MP_H_1_1_K2023_20250327_PAS_RRB-21831_S0_S0.png",
     "MP_H_1_1_K2023_20250327_PASM_RRB-21831_S0_S0.png"),
    
    ("MP_H_1_1_K2024_20250327_HE_RRB-24079_S0_S0.png",
     "MP_H_1_1_K2024_20250327_PAS_RRB-24079_S0_S0.png"),
    
    ("MP_H_1_1_K2024_20250327_HE_RRB-24079_S0_S0.png",
     "MP_H_1_1_K2024_20250327_MASSON_RRB-24079_S0_S0.png"),
    
    ("MP_H_1_1_K2024_20250327_PAS_RRB-24079_S0_S0.png",
     "MP_H_1_1_K2024_20250327_MASSON_RRB-24079_S0_S0.png")
]

# 遍历所有图像对进行匹配
for i, (img1_name, img2_name) in enumerate(image_pairs):
    # 构建完整路径
    img1_path = os.path.join(base_path, img1_name)
    img2_path = os.path.join(base_path, img2_name)
    
    print(f"\n=== 处理第 {i+1}/{len(image_pairs)} 对图像 ===")
    print(f"图像1: {img1_name}")
    print(f"图像2: {img2_name}")
    
    # 检查文件是否存在
    if not os.path.exists(img1_path):
        print(f"警告: {img1_path} 不存在，跳过此对图像")
        continue
    if not os.path.exists(img2_path):
        print(f"警告: {img2_path} 不存在，跳过此对图像")
        continue
    
    # 读取图像
    im0 = cv2.imread(img1_path)
    im1 = cv2.imread(img2_path)

    if im0 is None:
        print(f"错误: 无法读取图像 {img1_path}")
        continue
    if im1 is None:
        print(f"错误: 无法读取图像 {img2_path}")
        continue
    
    # 进行特征匹配
    start = time()
    mkpts_0, mkpts_1, conf = RDD.match_lg(im0, im1, resize=1024)
    match_time = time() - start
    mask = conf > 0.1
    mkpts_0 = mkpts_0[mask]
    mkpts_1 = mkpts_1[mask]
    print(f"找到 {len(mkpts_0)} 个匹配点，耗时 {match_time:.2f} 秒")
    
    # 绘制匹配结果
    canvas = draw_matches(mkpts_0, mkpts_1, im0, im1)
    
    # 创建可视化图像
    plt.figure(figsize=(15, 10))
    plt.imshow(canvas[..., ::-1])  # 将BGR转换为RGB显示
    plt.title(f"图像对 {i+1}: {img1_name} vs {img2_name}\n匹配点数量: {len(mkpts_0)}", fontsize=12)
    plt.axis('off')
    
    # 保存结果图像（可选）
    save_path = f"./matchres/match_result_pair_{i+1}.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"结果已保存至: {save_path}")
    
    # 显示图像
    plt.show()

print("\n=== 所有图像对处理完成 ===")