# -*- coding: utf-8 -*-
"""
VLM结果处理器 - VLM Result Processor
负责整理VLM分析结果，将其与视频片段关联并输出为结构化JSON
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class VLMResultProcessor:
    """
    VLM结果处理器
    
    """
    
    def __init__(self):
        """初始化VLM结果处理器"""
        pass
    
    def process_vlm_results(
        self,
        clip_files: List[str],
        vlm_results: List[Dict[str, str]],
        output_file: Optional[str] = None
    ) -> List[Dict]:
        """
        处理VLM分析结果并整合片段信息
        
        Args:
            clip_files: 视频片段文件路径列表
            vlm_results: VLM分析结果列表，每个元素格式为:
                        {"导演": "...", "视频内容": "...", "摄影": "..."}
            output_file: 输出JSON文件路径（可选）
            
        Returns:
            List[Dict]: 整理后的结果列表
                [
                    {
                        "fragment": "output/clips/video_scene_001.mp4",
                        "director": "展示产品细节",
                        "content": "模特在户外展示白色连衣裙",
                        "photography": "中景跟拍镜头"
                    },
                    ...
                ]
        """
        if len(clip_files) != len(vlm_results):
            logging.warning(
                f"片段数量({len(clip_files)})与VLM结果数量({len(vlm_results)})不一致"
            )
        
        processed_results = []
        
        # 取两者中较小的长度，避免索引越界
        min_length = min(len(clip_files), len(vlm_results))
        
        for i in range(min_length):
            clip_file = clip_files[i]
            vlm_result = vlm_results[i]
            
            # 提取并转换字段
            processed_item = {
                "fragment": clip_file,
                "director": vlm_result.get("导演", ""),
                "content": vlm_result.get("视频内容", ""),
                "photography": vlm_result.get("摄影", "")
            }
            
            processed_results.append(processed_item)
            
            logging.info(
                f"处理片段 {i+1}/{min_length}: {Path(clip_file).name}\n"
                f"  导演: {processed_item['director']}\n"
                f"  内容: {processed_item['content']}\n"
                f"  摄影: {processed_item['photography']}"
            )
        
        # 保存到文件
        if output_file:
            self.save_results(processed_results, output_file)
        
        logging.info(f"VLM结果处理完成，共 {len(processed_results)} 个片段")
        
        return processed_results
    
    def process_from_clip_dir(
        self,
        clip_dir: str,
        vlm_results: List[Dict[str, str]],
        output_file: Optional[str] = None,
        pattern: str = "*.mp4"
    ) -> List[Dict]:
        """
        从片段目录读取文件并处理VLM结果
        
        Args:
            clip_dir: 片段目录路径
            vlm_results: VLM分析结果列表
            output_file: 输出JSON文件路径（可选）
            pattern: 文件匹配模式（默认 *.mp4）
            
        Returns:
            List[Dict]: 整理后的结果列表
        """
        clip_path = Path(clip_dir)
        if not clip_path.exists():
            raise FileNotFoundError(f"片段目录不存在: {clip_dir}")
        
        # 获取所有片段文件并排序
        clip_files = sorted(clip_path.glob(pattern))
        clip_files_str = [str(f) for f in clip_files]
        
        logging.info(f"从目录加载 {len(clip_files_str)} 个片段文件: {clip_dir}")
        
        return self.process_vlm_results(clip_files_str, vlm_results, output_file)
    
    def save_results(self, results: List[Dict], output_file: str):
        """
        保存处理结果到JSON文件
        
        Args:
            results: 处理后的结果列表
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logging.info(f"VLM处理结果已保存到: {output_file}")
    
    def load_vlm_results(self, vlm_file: str) -> List[Dict[str, str]]:
        """
        加载VLM原始结果文件
        
        Args:
            vlm_file: VLM结果JSON文件路径
            
        Returns:
            List[Dict[str, str]]: VLM结果列表
        """
        vlm_path = Path(vlm_file)
        if not vlm_path.exists():
            raise FileNotFoundError(f"VLM结果文件不存在: {vlm_file}")
        
        with open(vlm_path, 'r', encoding='utf-8') as f:
            vlm_data = json.load(f)
        
        logging.info(f"加载VLM结果: {len(vlm_data)} 个分析结果")
        return vlm_data

