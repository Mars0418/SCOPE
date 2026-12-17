"""Ordered parallel file reads and OpenCV decoding. No image cache or pixel changes."""
from concurrent.futures import ThreadPoolExecutor
import cv2
_POOL=ThreadPoolExecutor(max_workers=4,thread_name_prefix="scope-rgb")
def read_rgb(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:raise OSError("Cannot decode RGB image: "+str(path))
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
def read_rgb_views(paths):
    return list(_POOL.map(read_rgb,paths))
