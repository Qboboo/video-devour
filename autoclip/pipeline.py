# -*- coding: utf-8 -*-
"""
AutoClip Pipeline - 视频自动剪辑完整流程
"""
import os
import json
import logging
from datetime import datetime
from pathlib import Path

from asr.asr_engine_paraformer_v2 import VideoDevourASRParaformerV2
from algorithm.sentence_reconstructor import SentenceReconstructor
from algorithm.detector import detect_and_merge_scenes
from algorithm.audio_aligner import AudioAligner
from algorithm.video_handler import cut_videos_by_aligned_scenes, extract_frames_from_videos
from algorithm.image_processor import process_all_frames, analyze_scenes_with_vlm
from algorithm.vlm_result_processor import VLMResultProcessor
import config


def _setup_output_dir(video_path: str):
    """创建带时间戳的输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    main_output_folder = f"autoclip_{video_name}_{timestamp}"
    main_output_path = os.path.join(config.OUTPUT_DIR, main_output_folder)
    os.makedirs(main_output_path, exist_ok=True)
    
    return main_output_path


def _run_asr_and_reconstruct(video_path: str, output_dir: str, asr_engine=None):
    """ASR识别并重建完整句子"""
    logging.info("--- 步骤 1 & 2: ASR识别与句子重建 ---")
    
    if asr_engine is None:
        asr_engine = VideoDevourASRParaformerV2()
    
    # ASR识别
    asr_result = asr_engine.devour_video(video_path)
    asr_path = os.path.join(output_dir, "asr_result.json")
    with open(asr_path, 'w', encoding='utf-8') as f:
        json.dump(asr_result, f, ensure_ascii=False, indent=2)
    logging.info(f"ASR结果已保存: {asr_path}")
    
    # 句子重建
    reconstructor = SentenceReconstructor()
    complete_sentences = reconstructor._reconstruct(asr_result['transcript'])
    
    sentence_path = os.path.join(output_dir, "complete_sentences.json")
    with open(sentence_path, 'w', encoding='utf-8') as f:
        json.dump(complete_sentences, f, ensure_ascii=False, indent=2)
    
    logging.info(f"句子重建完成: {len(asr_result['transcript'])} 片段 → {len(complete_sentences)} 完整句子")
    return complete_sentences


def _detect_and_align_scenes(video_path: str, complete_sentences: list, output_dir: str, min_duration: float = 5.0):
    """场景检测并对齐到音频边界"""
    logging.info("--- 步骤 3 & 4: 场景检测与音频对齐 ---")
    
    # 场景检测
    merged_scenes, fps = detect_and_merge_scenes(video_path, min_duration=min_duration)
    logging.info(f"场景检测完成: {len(merged_scenes)} 个场景")
    
    # 音频对齐
    aligner = AudioAligner(tolerance_ratio=0.2)
    aligned_scenes = aligner.align_scenes_to_audio(merged_scenes, complete_sentences, fps)
    
    aligned_path = os.path.join(output_dir, "aligned_scenes.json")
    with open(aligned_path, 'w', encoding='utf-8') as f:
        json.dump(aligned_scenes, f, ensure_ascii=False, indent=2)
    
    adjusted_count = sum(1 for s in aligned_scenes if s['adjusted'])
    logging.info(f"音频对齐完成: {adjusted_count}/{len(aligned_scenes)} 个场景已调整")
    
    return aligned_scenes


def _cut_and_extract_frames(video_path: str, aligned_scenes: list, output_dir: str):
    """切分视频并提取帧"""
    logging.info("--- 步骤 5-7: 视频切分、帧提取、帧处理 ---")
    
    # 切分视频
    logging.info(f"开始切分视频，共 {len(aligned_scenes)} 个场景")
    videocut_path = cut_videos_by_aligned_scenes(aligned_scenes, video_path, output_dir=output_dir)
    
    if videocut_path:
        logging.info(f"视频切分完成，输出目录: {videocut_path}")
        
        # 提取帧
        logging.info("开始从视频片段提取关键帧")
        extract_frames_from_videos(videocut_path=videocut_path, output_dir=output_dir)
        logging.info("帧提取完成")
        
        # 处理帧
        logging.info("开始处理帧（去重、压缩）")
        process_all_frames(output_dir=output_dir)
        logging.info("帧处理完成")
    else:
        logging.error("视频切分失败，跳过后续步骤")
    
    return videocut_path


def _analyze_with_vlm(output_dir: str):
    """VLM分析并整理结果"""
    logging.info("--- 步骤 8 & 9: VLM分析与结果整理 ---")
    
    # VLM分析
    vlm_results_dict = analyze_scenes_with_vlm(output_dir)
    
    # 提取结果列表（按场景顺序）
    scene_names = sorted(vlm_results_dict.keys())
    vlm_results = [vlm_results_dict[name]['analysis'] for name in scene_names]
    
    vlm_path = os.path.join(output_dir, "vlm_analysis_results.json")
    with open(vlm_path, 'w', encoding='utf-8') as f:
        json.dump(vlm_results, f, ensure_ascii=False, indent=2)
    
    # 整理结果
    processor = VLMResultProcessor()
    clip_dir = os.path.join(output_dir, 'videocut')
    final_path = os.path.join(output_dir, "final_results.json")
    
    final_results = processor.process_from_clip_dir(clip_dir, vlm_results, output_file=final_path)
    
    logging.info(f"VLM分析完成: {len(final_results)} 个片段")
    return final_results


def run_pipeline(video_path: str, output_dir: str = None, min_duration: float = 5.0, skip_vlm: bool = False, asr_engine=None):
    """运行完整Pipeline
    
    Args:
        video_path: 输入视频路径
        output_dir: 输出目录（None则自动创建带时间戳的目录）
        min_duration: 最小场景时长（秒）
        skip_vlm: 是否跳过VLM分析
        asr_engine: ASR引擎实例（None则使用默认）
    
    Returns:
        final_results: VLM分析结果（如果skip_vlm=True则返回None）
    """
    try:
        # 配置日志格式
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            force=True  # 强制重新配置
        )
        
        # 如果未指定输出目录，自动创建带时间戳的目录
        if output_dir is None:
            output_dir = _setup_output_dir(video_path)
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        logging.info("=" * 80)
        logging.info("AutoClip Pipeline 启动")
        logging.info("=" * 80)
        logging.info(f"输入视频: {video_path}")
        logging.info(f"输出目录: {output_dir}")
        logging.info(f"最小场景时长: {min_duration}秒")
        logging.info(f"VLM分析: {'跳过' if skip_vlm else '启用'}")
        logging.info("=" * 80)
        
        # 步骤 1-2: ASR + 句子重建
        logging.info("\n" + "=" * 80)
        logging.info("步骤 1-2: ASR识别与句子重建")
        logging.info("=" * 80)
        complete_sentences = _run_asr_and_reconstruct(video_path, output_dir, asr_engine)
        logging.info(f"✓ 完成句子重建，共 {len(complete_sentences)} 句")
        
        # 步骤 3-4: 场景检测 + 音频对齐
        logging.info("\n" + "=" * 80)
        logging.info("步骤 3-4: 场景检测与音频对齐")
        logging.info("=" * 80)
        aligned_scenes = _detect_and_align_scenes(video_path, complete_sentences, output_dir, min_duration)
        logging.info(f"✓ 完成场景对齐，共 {len(aligned_scenes)} 个场景")
        
        # 步骤 5-7: 视频切分 + 帧提取 + 帧处理
        logging.info("\n" + "=" * 80)
        logging.info("步骤 5-7: 视频切分、帧提取、帧处理")
        logging.info("=" * 80)
        videocut_path = _cut_and_extract_frames(video_path, aligned_scenes, output_dir)
        if videocut_path:
            logging.info(f"✓ 完成视频切分和帧处理")
        
        # 步骤 8-9: VLM分析 + 结果整理
        final_results = None
        if not skip_vlm:
            logging.info("\n" + "=" * 80)
            logging.info("步骤 8-9: VLM分析与结果整理")
            logging.info("=" * 80)
            final_results = _analyze_with_vlm(output_dir)
            logging.info(f"✓ 完成VLM分析")
        else:
            logging.info("\n⊙ 跳过VLM分析（使用 --skip-vlm 参数）")
        
        logging.info("\n" + "=" * 80)
        logging.info("✓ AutoClip Pipeline 全部完成！")
        logging.info("=" * 80)
        logging.info(f"输出目录: {output_dir}")
        logging.info(f"  - 完整句子: complete_sentences.json")
        logging.info(f"  - 对齐场景: aligned_scenes.json")
        logging.info(f"  - 视频片段: videocut/")
        logging.info(f"  - 关键帧: frames/")
        if not skip_vlm:
            logging.info(f"  - VLM分析: vlm_analysis_results.json")
            logging.info(f"  - 最终结果: final_results.json")
        logging.info("=" * 80)
        
        return final_results
        
    except Exception as e:
        logging.error("\n" + "=" * 80)
        logging.error(f"✗ Pipeline执行失败: {e}")
        logging.error("=" * 80, exc_info=True)
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='AutoClip Pipeline')
    parser.add_argument('video', type=str, help='输入视频路径')
    parser.add_argument('--output', type=str, default=None, help='输出目录')
    parser.add_argument('--min-duration', type=float, default=5.0, help='最小场景时长（秒）')
    parser.add_argument('--skip-vlm', action='store_true', help='跳过VLM分析')
    
    args = parser.parse_args()
    
    run_pipeline(
        video_path=args.video,
        output_dir=args.output,
        min_duration=args.min_duration,
        skip_vlm=args.skip_vlm
    )
