from scenedetect import VideoManager, SceneManager, ContentDetector


def detect_scenes(video_path):
    """
    检测视频场景
    
    Args:
        video_path: 视频路径
        
    Returns:
        scene_list: 场景列表
        fps: 视频帧率
    """
    # 初始化视频管理器
    video_manager = VideoManager([video_path])
    video_manager.start()

    # 获取实际视频帧率
    fps = video_manager.get_framerate()

    # 计算最小场景长度
    min_scene_len_frames = int(fps * 1)

    # 创建场景管理器并添加检测器
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27, min_scene_len=min_scene_len_frames))

    # 检测场景
    scene_manager.detect_scenes(video_manager)

    # 获取场景列表
    scene_list = scene_manager.get_scene_list()

    # 清理资源
    video_manager.release()

    return scene_list, fps


def merge_short_scenes(scene_list, min_duration=5.0, fps=30.0):
    """
    合并短场景：将小于指定时长的场景合并到邻近场景
    
    Args:
        scene_list: 原始场景列表
        min_duration: 最小场景时长（秒）
        fps: 视频帧率
        
    Returns:
        merged_scenes: 合并后的场景列表
    """
    if not scene_list or len(scene_list) < 2:
        return scene_list

    if fps is None or fps <= 0:
        fps = 30.0

    merged_scenes = []
    i = 0

    while i < len(scene_list):
        current_scene = scene_list[i]
        start_frame = current_scene[0].get_frames()
        end_frame = current_scene[1].get_frames()
        duration = (end_frame - start_frame) / fps

        if duration >= min_duration:
            merged_scenes.append(current_scene)
            i += 1
            continue

        # 短场景合并
        merge_start = current_scene[0]
        merge_end = current_scene[1]
        j = i

        while j < len(scene_list):
            current_merge_scene = scene_list[j]
            current_duration = (merge_end.get_frames() - merge_start.get_frames()) / fps

            if current_duration >= min_duration:
                break

            j += 1
            if j < len(scene_list):
                merge_end = scene_list[j][1]

        # 添加合并后的场景
        merged_scenes.append((merge_start, merge_end))
        i = j + 1

    return merged_scenes


def detect_and_merge_scenes(video_path, min_duration=5.0):
    """
    检测场景并合并短场景
    
    Args:
        video_path: 视频路径
        min_duration: 最小场景时长（秒）
        
    Returns:
        merged_scenes: 合并后的场景列表
        fps: 视频帧率
    """
    # 检测场景
    scenes, fps = detect_scenes(video_path)
    
    if not scenes:
        return scenes, fps
    
    # 合并短场景
    merged_scenes = merge_short_scenes(scenes, min_duration, fps)
    
    return merged_scenes, fps