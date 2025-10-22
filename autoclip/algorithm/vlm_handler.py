
import logging
import json
import asyncio
import aiohttp
import base64
from typing import List, Dict
from PIL import Image
import io
import config


class VLMHandler:
    """
    VLM 处理器 - 用于分析视频场景的多帧图片并生成场景描述
    """

    def __init__(self, max_concurrent: int = 10, temperature: float = 0.6):
        """
        初始化VLM处理器
        
        Args:
            max_concurrent: 最大并发数
            temperature: 温度参数
        """
        try:
            self.max_concurrent = max_concurrent
            self.temperature = temperature
            
            # 从 config 读取配置
            self.api_url = config.VLM_API_URL
            self.api_key = config.VLM_API_KEY
            self.model_type = config.VLM_MODEL_TYPE
            
            self.session = None
            
            # 事件循环和信号量
            self._loop = None
            self._semaphore = None
            
            logging.info(f"VLM 处理器初始化成功，最大并发数: {max_concurrent}")
            logging.info(f"API URL: {self.api_url}")
            logging.info(f"Model: {self.model_type}")
        except Exception as e:
            logging.error(f"VLM 处理器初始化失败: {e}", exc_info=True)
            raise

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        获取或创建 HTTP 会话
        
        Returns:
            aiohttp.ClientSession: HTTP 会话
        """
        if self.session is None or self.session.closed:
            connector = aiohttp.TCPConnector(
                limit=self.max_concurrent * 2,  
                limit_per_host=self.max_concurrent * 2,
                ttl_dns_cache=300
            )
            timeout = aiohttp.ClientTimeout(total=120)  # 多图片处理可能需要更长时间
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout
            )
        return self.session

    def close_sync(self):
        """
        同步关闭会话
        """
        if self.session and not self.session.closed:
            try:
                # 直接关闭连接器，不依赖事件循环
                if hasattr(self.session, '_connector') and self.session._connector:
                    self.session._connector.close()
                logging.info("HTTP 会话已同步关闭")
            except Exception as e:
                logging.warning(f"同步关闭会话时出错: {e}")

    def _image_to_base64(self, image_path: str) -> str:
        """
        将图片转换为 base64 编码
        
        Args:
            image_path: 图片路径
            
        Returns:
            str: base64 编码的图片数据 URL
        """
        with Image.open(image_path) as img:
            # 转换为 RGB（如果是 RGBA）
            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGB')
            
            # 压缩图片（如果太大）
            max_size = (1024, 1024)
            if img.size[0] > max_size[0] or img.size[1] > max_size[1]:
                img.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # 转换为 base64
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            img_bytes = buffer.getvalue()
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            
            return f"data:image/jpeg;base64,{img_base64}"

    async def _analyze_scene_async(
        self,
        image_paths: List[str],
        scene_name: str = "",
        max_retries: int = 3
    ) -> Dict[str, str]:
        """
        异步分析场景的多张图片
        
        Args:
            image_paths: 图片路径列表
            scene_name: 场景名称（用于日志）
            max_retries: 最大重试次数
            
        Returns:
            dict: 包含场景分析结果的字典，格式为:
                  {"导演": "...", "视频内容": "...", "摄影": "..."}
        """
        semaphore = self._get_semaphore()
        async with semaphore:
            for attempt in range(1, max_retries + 1):
                try:
                    logging.info(
                        f"[{scene_name}] 开始分析场景，共 {len(image_paths)} 张图片 "
                        f"(尝试 {attempt}/{max_retries})"
                    )
                    
                    session = await self._get_session()
                    
                    # 构建 content 列表，先添加所有图片
                    content = []
                    for img_path in image_paths:
                        image_data_url = self._image_to_base64(img_path)
                        content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url
                            }
                        })
                    
                    prompt = (
                        f"你是一个视频片段分析专家，你需要根据我提供的视频帧（按时间顺序排列）来分析这个视频片段。\n"
                        f"1. 这些图片是从同一个视频片段中提取的关键帧，请综合分析这个片段的内容。\n"
                        f"2. 视频内容：用简短的语言描述这个片段中展示了什么，最好不超过30个字。\n"
                        f"3. 导演：描述视频对产品/主体做的具体动作，如：展示产品细节、展示上身效果、引导模特下车展示产品等与产品相关的具体内容。\n"
                        f"4. 摄影：描述视频的拍摄手法，如：远景跟拍、特写镜头、中景镜头、运动镜头等与镜头相关的描述。\n"
                        f"5. 你需要结构化的回复，并且使用json格式。\n"
                        f'回复样例：{{"导演": "展示产品细节", "视频内容": "模特在户外展示白色连衣裙", "摄影": "中景跟拍镜头"}}'
                    )
                    content.append({
                        "type": "text",
                        "text": prompt
                    })
                    
                    # 构建请求体
                    payload = {
                        "model": self.model_type,
                        "messages": [
                            {
                                "role": "user",
                                "content": content
                            }
                        ],
                        "temperature": self.temperature,
                        "max_tokens": 500
                    }
                    
                    # 构建请求头
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}"
                    }
                    
                    # 发送请求
                    logging.debug(f"[{scene_name}] 发送 API 请求...")
                    async with session.post(self.api_url, json=payload, headers=headers) as response:
                        response.raise_for_status()
                        result = await response.json()
                        logging.debug(f"[{scene_name}] API 响应成功")
                    
                    # 解析响应
                    if 'choices' in result and len(result['choices']) > 0:
                        content_text = result['choices'][0]['message']['content']
                        
                        # 提取 JSON
                        if '```json' in content_text:
                            json_str = content_text.split('```json')[1].split('```')[0].strip()
                        elif '```' in content_text:
                            json_str = content_text.split('```')[1].split('```')[0].strip()
                        else:
                            json_str = content_text.strip()
                        
                        analysis = json.loads(json_str)
                        
                        logging.info(
                            f"[{scene_name}] 场景分析完成。\n"
                            f"  导演: {analysis.get('导演', 'N/A')}\n"
                            f"  内容: {analysis.get('视频内容', 'N/A')}\n"
                            f"  摄影: {analysis.get('摄影', 'N/A')}"
                        )
                        
                        return analysis
                    else:
                        raise ValueError("API 返回空响应")
                
                except Exception as e:
                    logging.warning(
                        f"[{scene_name}] 场景分析失败 "
                        f"(尝试 {attempt}/{max_retries}): {e}"
                    )
                    if attempt == max_retries:
                        logging.error(
                            f"[{scene_name}] 场景分析失败，已达最大重试次数"
                        )
                        return {
                            "导演": "分析失败",
                            "视频内容": "处理失败",
                            "摄影": "分析失败"
                        }
                    
                    # 重试前等待
                    await asyncio.sleep(2)
            
            return {
                "导演": "分析失败",
                "视频内容": "处理失败",
                "摄影": "分析失败"
            }

    def _get_semaphore(self):
        """
        获取或创建信号量
        """
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore

    async def _analyze_scenes_batch_async(
        self,
        scenes_data: List[Dict[str, any]]
    ) -> List[Dict[str, str]]:
        """
        批量异步分析多个场景
        
        Args:
            scenes_data: 场景数据列表，每个元素为:
                        {"scene_name": "scene_001", "image_paths": [...]}
            
        Returns:
            List[Dict[str, str]]: 分析结果列表
        """
        logging.info(f"开始批量分析 {len(scenes_data)} 个场景...")
        
        # 创建所有任务
        tasks = [
            self._analyze_scene_async(
                scene['image_paths'],
                scene_name=scene.get('scene_name', f'scene_{i+1}')
            )
            for i, scene in enumerate(scenes_data)
        ]
        
        # 并发执行所有任务
        results = await asyncio.gather(*tasks)
        
        # 统计成功率
        successful = sum(1 for r in results if r.get('视频内容') != '处理失败')
        logging.info(f"批量分析完成，成功: {successful}/{len(results)}")
        
        return results

    def analyze_scene(
        self,
        image_paths: List[str],
        scene_name: str = ""
    ) -> Dict[str, str]:
        """
        分析单个场景（同步接口）
        
        Args:
            image_paths: 场景的图片路径列表
            scene_name: 场景名称
            
        Returns:
            dict: 场景分析结果，格式为:
                  {"导演": "...", "视频内容": "...", "摄影": "..."}
        """
        loop = self._get_or_create_loop()
        
        result = loop.run_until_complete(
            self._analyze_scene_async(image_paths, scene_name)
        )
        return result

    def analyze_scenes_batch(
        self,
        scenes_data: List[Dict[str, any]]
    ) -> List[Dict[str, str]]:
        """
        批量分析多个场景（同步接口）
        
        Args:
            scenes_data: 场景数据列表，每个元素为:
                        {"scene_name": "scene_001", "image_paths": [...]}
            
        Returns:
            List[Dict[str, str]]: 分析结果列表
        """
        loop = self._get_or_create_loop()
        
        results = loop.run_until_complete(
            self._analyze_scenes_batch_async(scenes_data)
        )
        
        return results

    def _get_or_create_loop(self):
        """
        获取或创建事件循环
        """
        if self._loop is None or self._loop.is_closed():
            try:
                # 尝试获取当前事件循环
                self._loop = asyncio.get_event_loop()
                if self._loop.is_closed():
                    raise RuntimeError("Event loop is closed")
            except RuntimeError:
                # 如果没有事件循环或已关闭，创建新的
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
        return self._loop

    async def close(self):
        """
        关闭 HTTP 会话
        """
        if self.session and not self.session.closed:
            await self.session.close()
            logging.info("HTTP 会话已关闭")

    def __del__(self):
        """
        析构函数，确保资源释放
        """
        try:
            self.close_sync()
            
            # 关闭事件循环
            if self._loop and not self._loop.is_closed():
                self._loop.close()
        except Exception:
            pass
