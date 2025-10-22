"""
Video Cutter - 基于场景检测的视频剪辑工具
使用音频对齐后的场景片段对视频进行智能剪辑
"""

import os
import logging
import subprocess
from pathlib import Path
from typing import List, Dict

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def check_ffmpeg_available():
    """检查FFmpeg是否可用"""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


class VideoCutter:
    """
    视频剪辑器 - 基于场景检测结果对视频进行剪辑
    """

    def __init__(self, output_dir: str = "output/clips"):
        """
        初始化视频剪辑器

        Args:
            output_dir: 输出目录路径
        """
        # 检查FFmpeg是否可用
        if not check_ffmpeg_available():
            raise RuntimeError("FFmpeg 或 FFprobe 未安装或不在系统路径中，请先安装FFmpeg")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"视频剪辑器初始化完成，输出目录: {self.output_dir}")

    def cut_video_by_aligned_scenes(self,
                                    video_path: str,
                                    aligned_scenes: List[Dict],
                                    output_format: str = "mp4") -> List[str]:
        """
        根据音频对齐后的场景时间戳剪辑视频

        Args:
            video_path: 输入视频路径
            aligned_scenes: 音频对齐后的场景列表，格式为:
                [
                    {
                        'scene_id': 'scene_001',
                        'start_time': 0.0,
                        'end_time': 5.5,
                        'duration': 5.5,
                        ...
                    },
                    ...
                ]
            output_format: 输出格式 (mp4, avi, mov等)

        Returns:
            List[str]: 生成的剪辑文件路径列表
        """
        logging.info(f"开始基于音频对齐场景剪辑视频: {video_path}")

        try:
            if not aligned_scenes:
                logging.warning("没有对齐场景数据，无法剪辑")
                return []

            logging.info(f"共 {len(aligned_scenes)} 个对齐场景")

            # 生成剪辑文件
            clip_files = self._extract_aligned_clips(video_path, aligned_scenes, output_format)

            logging.info(f"视频剪辑完成，共生成 {len(clip_files)} 个片段")
            return clip_files

        except Exception as e:
            logging.error(f"视频剪辑失败: {str(e)}")
            raise

    def _extract_aligned_clips(self,
                              video_path: str,
                              aligned_scenes: List[Dict],
                              output_format: str) -> List[str]:
        """
        提取音频对齐后的视频片段 (使用FFmpeg)

        Args:
            video_path: 输入视频路径
            aligned_scenes: 对齐后的场景列表
            output_format: 输出格式

        Returns:
            List[str]: 生成的剪辑文件路径列表
        """
        video_name = Path(video_path).stem
        clip_files = []

        # 获取视频信息
        duration = self._get_video_duration(video_path)
        logging.info(f"视频信息: 时长={duration:.2f}s")

        for i, scene in enumerate(aligned_scenes, 1):
            try:
                # 获取对齐后的时间范围
                start_time = scene['start_time']
                end_time = scene['end_time']
                clip_duration = scene['duration']
                scene_id = scene.get('scene_id', f'scene_{i:03d}')

                logging.info(f"剪辑片段 {i}: {start_time:.2f}s - {end_time:.2f}s (时长: {clip_duration:.2f}s)")
                
                # 如果有调整信息，记录日志
                if scene.get('adjusted', False):
                    logging.info(f"  调整信息: {scene.get('adjustment_info', 'N/A')}")

                # 生成输出文件名
                output_filename = f"{video_name}_{scene_id}_{start_time:.1f}-{end_time:.1f}.{output_format}"
                output_path = self.output_dir / output_filename

                # 使用FFmpeg提取片段
                self._extract_clip_with_ffmpeg(
                    video_path,
                    str(output_path),
                    start_time,
                    end_time
                )

                clip_files.append(str(output_path))
                logging.info(f"片段 {i} 保存完成: {output_filename}")

            except Exception as e:
                logging.error(f"剪辑片段 {i} 失败: {str(e)}")
                continue

        return clip_files

    def _get_video_fps(self, video_path: str) -> float:
        """获取视频帧率"""
        cmd = [
            'ffprobe', '-v', 'quiet', '-select_streams', 'v:0',
            '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        fps_str = result.stdout.strip()
        if '/' in fps_str:
            numerator, denominator = fps_str.split('/')
            return float(numerator) / float(denominator)
        return float(fps_str)

    def _get_video_duration(self, video_path: str) -> float:
        """获取视频时长"""
        cmd = [
            'ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
            '-of', 'csv=p=0', video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())

    def _extract_clip_with_ffmpeg(self, input_path: str, output_path: str,
                                 start_time: float, end_time: float):
        """使用FFmpeg提取视频片段"""
        cmd = [
            'ffmpeg', '-y',  # -y 覆盖输出文件
            '-ss', str(start_time),  # 开始时间
            '-i', input_path,  # 输入文件
            '-t', str(end_time - start_time),  # 持续时间
            '-c:v', 'libx264',  # 视频编码器
            '-c:a', 'aac',  # 音频编码器
            '-preset', 'fast',  # 编码预设
            '-crf', '23',  # 质量因子
            '-avoid_negative_ts', '1',  # 避免负时间戳
            output_path
        ]

        # 运行FFmpeg命令
        subprocess.run(cmd, check=True, capture_output=True, text=True)

