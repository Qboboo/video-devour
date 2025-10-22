# -*- coding: utf-8 -*-
"""
音频对齐模块 - Audio Aligner
负责将场景检测边界对齐到完整句子边界，确保切割时不会切断完整的句子
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class AudioAligner:
    """
    音频对齐器

    """
    
    def __init__(self, tolerance_ratio: float = 0.2):
        """
        初始化音频对齐器
        
        Args:
            tolerance_ratio: 容忍度比例（默认0.2，即20%）
                - 如果场景边界距离句子结束 < 20%的句子长度，调整到句子结束
                - 如果场景边界距离句子开始 < 20%的句子长度，调整到句子开始
        """
        self.tolerance_ratio = tolerance_ratio
    
    def find_nearest_sentence_boundary(self, time_point: float, 
                                       complete_sentences: List[Dict]) -> Optional[Dict]:
        """
        查找距离给定时间点最近的句子边界信息
        
        Args:
            time_point: 时间点（秒）
            complete_sentences: 完整句子列表

        """
        if not complete_sentences:
            return None
        
        # 检查时间点在哪个位置
        for i, sentence in enumerate(complete_sentences):
            sent_start = sentence['start_time']
            sent_end = sentence['end_time']
            sent_duration = sentence['duration']
            
            if sent_start < time_point < sent_end:
                distance_to_start = time_point - sent_start
                distance_to_end = sent_end - time_point
                
                # 计算距离比例
                ratio_to_start = distance_to_start / sent_duration
                ratio_to_end = distance_to_end / sent_duration
                
                # 决定调整策略
                if ratio_to_end < self.tolerance_ratio:
                    action = 'adjust_to_end'
                elif ratio_to_start < self.tolerance_ratio:
                    action = 'adjust_to_start'
                else:
                    action = 'keep'
                
                return {
                    'in_sentence': True,
                    'in_gap': False,
                    'nearest_start': sent_start,
                    'nearest_end': sent_end,
                    'distance_to_start': distance_to_start,
                    'distance_to_end': distance_to_end,
                    'ratio_to_start': ratio_to_start,
                    'ratio_to_end': ratio_to_end,
                    'sentence': sentence,
                    'action': action
                }
            
            if i < len(complete_sentences) - 1:
                next_sentence = complete_sentences[i + 1]
                next_start = next_sentence['start_time']
                
                if sent_end <= time_point <= next_start:
                    return {
                        'in_sentence': False,
                        'in_gap': True,
                        'nearest_start': next_start,
                        'nearest_end': sent_end,
                        'distance_to_start': next_start - time_point,
                        'distance_to_end': time_point - sent_end,
                        'sentence': sentence,
                        'next_sentence': next_sentence,
                        'action': 'keep' 
                    }
        
        return {
            'in_sentence': False,
            'in_gap': False,
            'action': 'keep'
        }
    
    def align_scene_boundary(self, scene_end: float, 
                            complete_sentences: List[Dict]) -> Tuple[float, str]:
        """
        对齐单个场景边界到最近的完整句子边界
        
        Args:
            scene_end: 场景结束时间（秒）
            complete_sentences: 完整句子列表
            
        """
        boundary_info = self.find_nearest_sentence_boundary(scene_end, complete_sentences)
        
        if not boundary_info:
            return scene_end, "无ASR数据，保持原样"
        
        action = boundary_info['action']
        
        if action == 'keep':
            if boundary_info['in_gap']:
                return scene_end, f"在句子间隙 [{boundary_info['nearest_end']:.2f}s - {boundary_info['nearest_start']:.2f}s]，保持不变"
            else:
                return scene_end, "距离句子边界较远，保持不变"
        
        elif action == 'adjust_to_end':
            adjusted_time = boundary_info['nearest_end']
            offset = adjusted_time - scene_end
            ratio = boundary_info['ratio_to_end']
            return adjusted_time, f"调整到句子结束 (距离: {offset:.2f}s, 比例: {ratio:.1%})"
        
        elif action == 'adjust_to_start':
            adjusted_time = boundary_info['nearest_start']
            offset = scene_end - adjusted_time
            ratio = boundary_info['ratio_to_start']
            return adjusted_time, f"调整到句子开始 (距离: {offset:.2f}s, 比例: {ratio:.1%})"
        
        return scene_end, "未知情况，保持不变"
    
    def align_scenes_to_audio(self, scenes: List[Tuple], 
                             complete_sentences: List[Dict],
                             fps: float = 30.0) -> List[Dict]:
        """
        将所有场景边界对齐到音频边界
        
        Args:
            scenes: 场景列表 [(start_timecode, end_timecode), ...]
            complete_sentences: 完整句子列表
            fps: 视频帧率
            
        """
        if not scenes:
            logging.warning("场景列表为空")
            return []
        
        aligned_scenes = []
        
        for i, scene in enumerate(scenes):
            # 提取时间
            if hasattr(scene[0], 'get_seconds'):
                scene_start = scene[0].get_seconds()
                scene_end = scene[1].get_seconds()
            else:
                scene_start = float(scene[0]) if not isinstance(scene[0], float) else scene[0]
                scene_end = float(scene[1]) if not isinstance(scene[1], float) else scene[1]
            
            original_end = scene_end
            
            # 对齐结束边界
            adjusted_end, adjustment_info = self.align_scene_boundary(scene_end, complete_sentences)
            
            if i > 0:
                scene_start = aligned_scenes[-1]['end_time']
            
            # 查找这个场景包含的完整句子
            scene_sentences = []
            for sentence in complete_sentences:
                sent_start = sentence['start_time']
                sent_end = sentence['end_time']
                
                if not (sent_end <= scene_start or sent_start >= adjusted_end):
                    scene_sentences.append(sentence)
            
            duration = adjusted_end - scene_start
            is_adjusted = abs(adjusted_end - original_end) > 0.01
            
            aligned_scene = {
                'scene_id': f'scene_{i+1:03d}',
                'start_time': scene_start,
                'end_time': adjusted_end,
                'duration': duration,
                'original_end': original_end,
                'adjusted': is_adjusted,
                'adjustment_offset': adjusted_end - original_end,
                'adjustment_info': adjustment_info,
                'sentences': scene_sentences,
                'sentence_count': len(scene_sentences)
            }
            
            aligned_scenes.append(aligned_scene)
            
            # 记录对齐信息
            if is_adjusted:
                logging.info(f"场景{i+1} 已调整: {scene_start:.2f}s - {adjusted_end:.2f}s ({adjustment_info})")
        
        logging.info(f"场景对齐完成: 共 {len(aligned_scenes)} 个场景，其中 {sum(1 for s in aligned_scenes if s['adjusted'])} 个已调整")
        return aligned_scenes

