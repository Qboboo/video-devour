# -*- coding: utf-8 -*-
"""
句子重建模块 - Sentence Reconstructor
负责从ASR碎片中重建完整的语义句子
"""

import json
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class SentenceReconstructor:
    """
    句子重建器
    
    """
    
    def __init__(self):
        """
        初始化句子重建器

        """
        self.sentence_end_markers = ('。', '？', '！', '?', '!', '.', '…')
        self.continue_markers = ('，', '、', ',', '：', ':', '；', ';')
    
    def reconstruct_from_file(self, asr_file_path: str) -> List[Dict]:
        """
        从ASR文件重建完整句子（主入口函数）
        
        Args:
            asr_file_path: ASR结果JSON文件路径

        """
        # 加载ASR结果
        asr_path = Path(asr_file_path)
        if not asr_path.exists():
            raise FileNotFoundError(f"ASR结果文件不存在: {asr_file_path}")
        
        with open(asr_path, 'r', encoding='utf-8') as f:
            asr_data = json.load(f)
        
        # 处理可能的数据格式
        if isinstance(asr_data, list) and len(asr_data) > 0:
            asr_transcript = asr_data[0].get('transcript', [])
        elif isinstance(asr_data, dict):
            asr_transcript = asr_data.get('transcript', [])
        else:
            asr_transcript = []
        
        # 重建完整句子
        return self._reconstruct(asr_transcript)
    
    def _reconstruct(self, asr_transcript: List[Dict]) -> List[Dict]:
        """
        从ASR碎片中重建完整的语义句子
        
        规则：
        - 逗号、顿号、冒号 → 继续合并
        - 句号、问号、感叹号 → 结束一个完整句子
        
        Args:
            asr_transcript: ASR原始片段列表
            
        """
        if not asr_transcript:
            logging.warning("ASR transcript为空")
            return []
        
        complete_sentences = []
        current_sentence = {
            'text': '',
            'start_time': None,
            'end_time': None,
            'fragments': []
        }
        
        for segment in asr_transcript:
            text = segment.get('sentence', '').strip()
            if not text:
                continue
            
            # 第一个片段，设置起始时间
            if current_sentence['start_time'] is None:
                current_sentence['start_time'] = segment['start_time']
            
            # 累加文本和片段
            current_sentence['text'] += text
            current_sentence['end_time'] = segment['end_time']
            current_sentence['fragments'].append(segment)
            
            # 判断是否结束
            last_char = text[-1] if text else ''
            
            if last_char in self.sentence_end_markers:
                self._save_sentence(current_sentence, complete_sentences)
                current_sentence = {
                    'text': '',
                    'start_time': None,
                    'end_time': None,
                    'fragments': []
                }
            elif last_char in self.continue_markers:
                # 继续合并下一个片段
                continue
            else:
                # 但如果是最后一个片段，需要结束
                if segment == asr_transcript[-1]:
                    self._save_sentence(current_sentence, complete_sentences)
        
        if current_sentence['text'] and current_sentence['start_time'] is not None:
            self._save_sentence(current_sentence, complete_sentences)
        
        logging.info(f"重建完整句子: {len(asr_transcript)} 个片段 → {len(complete_sentences)} 个完整句子")
        
        return complete_sentences
    
    def _save_sentence(self, current_sentence: Dict, complete_sentences: List[Dict]):
        """
        保存当前句子到完整句子列表
        
        Args:
            current_sentence: 当前正在构建的句子
            complete_sentences: 完整句子列表
        """
        duration = current_sentence['end_time'] - current_sentence['start_time']
        complete_sentences.append({
            'text': current_sentence['text'],
            'start_time': current_sentence['start_time'],
            'end_time': current_sentence['end_time'],
            'duration': duration,
            'fragment_count': len(current_sentence['fragments']),
            'fragments': current_sentence['fragments'].copy()
        })

