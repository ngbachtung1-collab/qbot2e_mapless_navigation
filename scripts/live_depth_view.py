#!/usr/bin/env python3
"""Read-only display of the robot's live depth camera in metres."""
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Viewer(Node):
    def __init__(self):
        super().__init__('qbot_live_depth_view')
        self.lock=threading.Lock(); self.latest=None; self.frames=0
        self.sub=self.create_subscription(Image,'/qbot2e/depth/image_raw',self.receive,qos_profile_sensor_data)
    def receive(self,msg):
        if msg.encoding not in ('32FC1','16UC1','mono16'): return
        dtype=np.dtype(('>' if msg.is_bigendian else '<')+('f4' if msg.encoding=='32FC1' else 'u2'))
        row_bytes=msg.width*dtype.itemsize
        if msg.step<row_bytes or len(msg.data)<msg.height*msg.step:return
        arr=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=bytes(msg.data),strides=(msg.step,dtype.itemsize)).astype(np.float32)
        if msg.encoding!='32FC1':arr*=0.001
        arr[(arr<=0)|(~np.isfinite(arr))]=np.nan
        with self.lock:self.latest=arr;self.frames+=1

def main():
    rclpy.init(); node=Viewer(); worker=threading.Thread(target=rclpy.spin,args=(node,),daemon=True);worker.start()
    fig,ax=plt.subplots(); img=ax.imshow(np.full((480,640),np.nan),cmap='turbo_r',vmin=0.15,vmax=6.0,interpolation='nearest'); fig.colorbar(img,ax=ax,label='Depth (m)'); ax.set_title('Live depth camera — waiting for frames');ax.set_xlabel('Image x (pixels)');ax.set_ylabel('Image y (pixels)')
    def refresh(_):
        with node.lock: frame=node.latest; count=node.frames
        if frame is not None:img.set_data(frame);ax.set_title(f'Live depth camera — frame {count}')
        return (img,)
    animation=FuncAnimation(fig,refresh,interval=150,cache_frame_data=False)
    try:plt.show()
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        worker.join(timeout=1)
if __name__=='__main__':main()
