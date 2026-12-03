import random
import numpy as np
import cv2
from PIL import Image


def random_rotation(cfg_random_rotation, box, image):
    """
    Randomly rotate the image and box.
    """
    height, width = image.height, image.width
    max_degree = cfg_random_rotation["max_degree"]
    degree_list = cfg_random_rotation["degree_list"]
    prob_list = cfg_random_rotation["prob_list"]
    assert len(degree_list) == len(prob_list) and degree_list[-1] == 0
    sr_scale = cfg_random_rotation["sr_scale"]
    box = [_ * sr_scale for _ in box]

    max_rotation_angle = calculate_max_rotation_angle(box, [height, width])
    for i in range(len(degree_list)):
        if max_rotation_angle >= degree_list[i]:
            prob = prob_list[i]
            break

    max_rotation_angle = min(max_rotation_angle, max_degree)
    if not random.random() < prob or max_rotation_angle <= 0.2:
        image = image.crop(box)
        angle = 0
        return image, angle

    angle = random.uniform(-max_rotation_angle, max_rotation_angle)
    if abs(angle) <= 0.2:
        image = image.crop(box)
        angle = 0
        return image, angle

    image = np.array(image)
    image_rotated = crop_rotated_region(image, box, angle)
    image_rotated = Image.fromarray(image_rotated)
    return image_rotated, angle


def crop_rotated_region(image, box, angle):
    """
    从原图中crop旋转后的区域, 使用仿射变换避免黑边.

    Args:
        image: 原图像
        box: 原始box坐标 (x1, y1, x2, y2)
        angle: 旋转角度 (度)

    Returns:
        np.ndarray: crop后的图像 (无黑边)
    """
    x1, y1, x2, y2 = box
    
    # box中心点
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # box尺寸
    box_width = x2 - x1
    box_height = y2 - y1
    
    # 如果角度为0，直接crop
    if abs(angle) <= 0.2:
        return image[y1:y2, x1:x2]
    
    # 计算旋转矩阵（以box中心为旋转中心）
    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    
    # 旋转后的四个角点（用于确定变换后的图像大小）
    corners = np.array([
        [x1, y1, 1],  # 左上
        [x2, y1, 1],  # 右上  
        [x2, y2, 1],  # 右下
        [x1, y2, 1]   # 左下
    ]).T
    
    # 应用旋转变换到角点
    rotated_corners = rotation_matrix @ corners
    rotated_corners = rotated_corners.T
    
    # 计算旋转后的包围盒
    min_x = np.min(rotated_corners[:, 0])
    max_x = np.max(rotated_corners[:, 0])
    min_y = np.min(rotated_corners[:, 1])
    max_y = np.max(rotated_corners[:, 1])
    
    # 计算新的图像尺寸
    new_width = int(np.ceil(max_x - min_x))
    new_height = int(np.ceil(max_y - min_y))
    
    # 调整旋转矩阵，使旋转后的图像完全可见
    rotation_matrix[0, 2] += -min_x
    rotation_matrix[1, 2] += -min_y
    
    # 对整个图像进行旋转变换
    rotated_image = cv2.warpAffine(image, rotation_matrix, (new_width, new_height), 
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, 
                                   borderValue=(0, 0, 0))
    
    # 计算原始box在旋转后图像中的位置
    original_center_in_rotated = rotation_matrix @ np.array([center_x, center_y, 1])
    new_center_x, new_center_y = original_center_in_rotated[:2]
    
    # 计算crop区域（原始box大小的矩形）
    crop_x1 = int(new_center_x - box_width / 2)
    crop_y1 = int(new_center_y - box_height / 2)
    crop_x2 = crop_x1 + box_width
    crop_y2 = crop_y1 + box_height
    
    # 确保crop区域在旋转后图像范围内
    crop_x1 = max(0, crop_x1)
    crop_y1 = max(0, crop_y1)
    crop_x2 = min(new_width, crop_x2)
    crop_y2 = min(new_height, crop_y2)
    
    # 如果crop区域无效，返回空图像
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return np.zeros((box_height, box_width, 3), dtype=np.uint8)
    
    # 从旋转后的图像中crop出目标区域
    cropped = rotated_image[crop_y1:crop_y2, crop_x1:crop_x2]
    
    # 如果crop后的尺寸不够，需要padding
    if cropped.shape[0] != box_height or cropped.shape[1] != box_width:
        # 创建目标尺寸的图像
        final_cropped = np.zeros((box_height, box_width, 3), dtype=np.uint8)
        
        # 计算在目标图像中的位置
        h, w = cropped.shape[:2]
        start_y = max(0, (box_height - h) // 2)
        start_x = max(0, (box_width - w) // 2)
        end_y = min(box_height, start_y + h)
        end_x = min(box_width, start_x + w)
        
        # 复制有效区域
        final_cropped[start_y:end_y, start_x:end_x] = cropped[:end_y-start_y, :end_x-start_x]
        return final_cropped
    
    return cropped


def calculate_max_rotation_angle(box, image_shape):
    """
    Calculate the maximum rotation angle range of the box, so that the rotated box will not exceed the boundary.

    Args:
        box: (x1, y1, x2, y2) 
        image_shape: (height, width)

    Returns:
        tuple: (min_angle, max_angle) min and max rotation angles
    """
    x1, y1, x2, y2 = box
    height, width = image_shape    
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    corners_relative = np.array([
        [x1 - center_x, y1 - center_y],  # left-top
        [x2 - center_x, y1 - center_y],  # right-top
        [x2 - center_x, y2 - center_y],  # right-bottom
        [x1 - center_x, y2 - center_y]   # left-bottom
    ])
    
    def check_angle_valid(angle_deg: float) -> bool:
        """Check if the rotated box is within the image boundary under the given angle."""
        angle_rad = np.radians(angle_deg)
        cos_angle = np.cos(angle_rad)
        sin_angle = np.sin(angle_rad)
        
        for rel_x, rel_y in corners_relative:
            # rotated coordinates
            new_x = center_x + rel_x * cos_angle - rel_y * sin_angle
            new_y = center_y + rel_x * sin_angle + rel_y * cos_angle
            
            # check if out of bounds
            if new_x < 0 or new_x >= width or new_y < 0 or new_y >= height:
                return False
        return True
    
    def binary_search_max_angle(direction: int) -> float:
        """Binary search to find the maximum feasible angle, positive and negative search."""
        low, high = 0.0, 90.0
        tolerance = 0.1  # angle precision
        
        while high - low > tolerance:
            mid = (low + high) / 2
            test_angle = direction * mid
            
            if check_angle_valid(test_angle):
                low = mid
            else:
                high = mid
        
        return direction * low
    
    # search max angle in positive and negative directions
    max_positive_angle = binary_search_max_angle(1)
    max_negative_angle = binary_search_max_angle(-1)
    
    return min(abs(max_negative_angle), abs(max_positive_angle))
