# backend/algorithm/image_processor.py
import os
import sys
import shutil
import logging
import re

# 添加项目根目录到 sys.path，以便导入 config
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, '..', '..'))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import config

try:
    import cv2
    from skimage.metrics import structural_similarity as ssim
    import numpy as np

    IMAGE_LIBS_AVAILABLE = True
    
    def cv2_imread(filepath, flags=cv2.IMREAD_COLOR):
        """opencv中文路径读取"""
        try:
            return cv2.imdecode(np.fromfile(filepath, dtype=np.uint8), flags)
        except Exception as e:
            logging.error(f"读取图片失败 {filepath}: {e}")
            return None
            
except ImportError:
    IMAGE_LIBS_AVAILABLE = False
    cv2_imread = None

def _process_single_directory(directory, similarity_threshold=0.8):
    """
    Processes images in a single directory: resize, compare, and delete redundant frames.
    """
    logging.info(f"开始处理目录: {directory}")
    
    image_files = sorted([f for f in os.listdir(directory) if f.endswith('.jpg')])
    
    if not image_files:
        logging.info("该目录下没有找到图片。")
        return
    
    logging.info(f"找到 {len(image_files)} 张图片，开始处理...")

    # First, resize all images
    resized_count = 0
    for filename in image_files:
        filepath = os.path.join(directory, filename)
        try:
            img = cv2_imread(filepath)
            if img is None: continue
            resized_img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(filepath, resized_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            resized_count += 1
        except Exception as e:
            logging.error(f"处理图片 {filepath} 时出错: {e}")
    
    logging.info(f"完成图片压缩，共处理 {resized_count}/{len(image_files)} 张")
            
    # Start deduplication
    logging.info(f"开始去重，相似度阈值: {similarity_threshold}")
    deleted_count = 0
    i = 0
    while i < len(image_files) - 1:
        img1_path = os.path.join(directory, image_files[i])
        img2_path = os.path.join(directory, image_files[i+1])

        try:
            img1 = cv2_imread(img1_path, cv2.IMREAD_GRAYSCALE)
            img2 = cv2_imread(img2_path, cv2.IMREAD_GRAYSCALE)
            
            if img1 is None or img2 is None:
                i += 1
                continue
            
            similarity = ssim(img1, img2)
            
            if similarity > similarity_threshold:
                os.remove(img2_path)
                deleted_count += 1
                logging.info(f"删除冗余图片: {image_files[i+1]} (与 {image_files[i]} 相似度: {similarity:.3f})")
                image_files.pop(i + 1)
            else:
                # 记录不相似的情况（调试用）
                if i < 3:  # 只记录前几对，避免日志过多
                    logging.debug(f"保留图片: {image_files[i+1]} (相似度: {similarity:.3f} < {similarity_threshold})")
                i += 1
        except Exception as e:
            logging.error(f"比较图片 {image_files[i]} 和 {image_files[i+1]} 时出错: {e}")
            i += 1
    
    logging.info(f"去重完成，删除 {deleted_count} 张相似图片，剩余 {len(image_files)} 张")
    logging.info(f"目录 {directory} 处理完成")

def process_all_frames(output_dir=None, similarity_threshold=0.4):
    """
    处理所有提取的帧，检查依赖并进行去重
    
    Args:
        output_dir (str, optional): 输出目录路径（大文件夹）。如果未提供，使用默认输出目录
        similarity_threshold (float, optional): 相似度阈值（0-1），默认0.85。
                                                相似度超过此值的相邻帧会被删除
    """
    if not IMAGE_LIBS_AVAILABLE:
        logging.warning("跳过帧处理。请安装必要的库: pip install opencv-python-headless scikit-image numpy")
        print("跳过帧处理。请安装必要的库: pip install opencv-python-headless scikit-image numpy")
        return

    # 确定基础目录
    if output_dir is None:
        base_dir = config.OUTPUT_DIR
    else:
        base_dir = output_dir
    
    if not os.path.isdir(base_dir):
        logging.error(f"帧目录 '{base_dir}' 不存在。跳过帧处理。")
        return
        
    logging.info(f"--- 步骤 8: 开始处理和筛选帧 ---")
    logging.info(f"搜索帧目录: {base_dir}")
    
    # 查找所有 frames_ 开头的子目录
    processed_count = 0
    for dir_name in os.listdir(base_dir):
        if dir_name.startswith('frames_'):
            full_path = os.path.join(base_dir, dir_name)
            if os.path.isdir(full_path):
                _process_single_directory(full_path, similarity_threshold)
                processed_count += 1
    
    if processed_count > 0:
        logging.info(f"--- 图像处理和筛选完成，共处理 {processed_count} 个帧目录 ---")
    else:
        logging.warning("--- 未找到任何帧目录 ---")

def analyze_scenes_with_vlm(output_dir):
    """
    使用VLM分析每个场景的内容，生成导演、视频内容和摄影描述。
    同时为每个场景选择一个关键帧（中间帧）。

    Args:
        output_dir (str): 主输出目录路径。

    Returns:
        dict: 包含场景分析结果和关键帧的字典，格式为:
              {
                  "scene_001": {
                      "analysis": {"导演": "...", "视频内容": "...", "摄影": "..."},
                      "keyframe": "keyframes/scene_001.jpg"
                  },
                  ...
              }
    """
    logging.info("--- 开始使用 VLM 分析场景 ---")
    try:
        from vlm_handler import VLMHandler
        vlm_handler = VLMHandler()
    except Exception as e:
        logging.error(f"无法初始化VLM处理器，跳过场景分析: {e}")
        return {}

    # 创建关键帧目录
    keyframes_output_dir = os.path.join(output_dir, 'keyframes')
    os.makedirs(keyframes_output_dir, exist_ok=True)
    logging.info(f"关键帧将被复制到: {keyframes_output_dir}")
    
    # 收集所有场景数据
    scenes_data = []
    scene_info = {}  # 存储场景目录信息
    
    # 查找所有 frames_ 开头的子目录并排序
    frame_dirs = []
    for dir_name in os.listdir(output_dir):
        if dir_name.startswith('frames_') and os.path.isdir(os.path.join(output_dir, dir_name)):
            frame_dirs.append((dir_name, os.path.join(output_dir, dir_name)))
    
    frame_dirs.sort()  # 按目录名排序
    
    for dir_name, frame_dir in frame_dirs:
        image_files = sorted([f for f in os.listdir(frame_dir) if f.endswith('.jpg')])
        
        if not image_files:
            logging.warning(f"目录 '{frame_dir}' 中没有找到图片，跳过。")
            continue
        
        # 从目录名提取场景信息
        scene_name = '_'.join(dir_name.split('_')[1:3]) 
        
        # 准备所有去重后的图片路径供VLM分析
        image_paths = [os.path.join(frame_dir, img) for img in image_files]
        
        scenes_data.append({
            'scene_name': scene_name,
            'image_paths': image_paths
        })
        
        scene_info[scene_name] = {
            'dir_name': dir_name,
            'frame_dir': frame_dir,
            'image_files': image_files
        }
    
    if not scenes_data:
        logging.warning("未找到任何场景数据")
        return {}
    
    # 批量分析所有场景
    logging.info(f"准备分析 {len(scenes_data)} 个场景...")
    analysis_results = vlm_handler.analyze_scenes_batch(scenes_data)
    
    # 整理结果并选择关键帧
    results = {}
    for i, (scene_data, analysis) in enumerate(zip(scenes_data, analysis_results)):
        scene_name = scene_data['scene_name']
        info = scene_info[scene_name]
        image_files = info['image_files']
        frame_dir = info['frame_dir']
        
        # 选择中间帧作为关键帧
        middle_idx = len(image_files) // 2
        keyframe_file = image_files[middle_idx]
        
        # 复制关键帧
        source_path = os.path.join(frame_dir, keyframe_file)
        keyframe_filename = f"{scene_name}.jpg"
        dest_path = os.path.join(keyframes_output_dir, keyframe_filename)
        
        try:
            shutil.copy(source_path, dest_path)
            relative_path = os.path.join('keyframes', keyframe_filename)
            
            results[scene_name] = {
                'analysis': analysis,
                'keyframe': relative_path
            }
            
            logging.info(
                f"场景 {scene_name} 处理完成:\n"
                f"  导演: {analysis.get('导演', 'N/A')}\n"
                f"  内容: {analysis.get('视频内容', 'N/A')}\n"
                f"  摄影: {analysis.get('摄影', 'N/A')}\n"
                f"  关键帧: {relative_path}"
            )
            
        except Exception as e:
            logging.error(f"复制关键帧 '{source_path}' 到 '{dest_path}' 失败: {e}")
            results[scene_name] = {
                'analysis': analysis,
                'keyframe': None
            }
    
    logging.info(f"--- VLM 场景分析完成，共分析 {len(results)} 个场景 ---")
    return results
