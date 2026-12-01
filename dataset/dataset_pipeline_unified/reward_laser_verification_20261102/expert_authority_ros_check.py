import json, math, subprocess, sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from qbot2e_sim.msg import QbotObservation
from core.expert_collection import encode_accepted_tick
from expert_transition_recorder import parse_step_result
root='/home/tung/qbot2e_path_planning/src/qbot2e_sim';prefix='/qbot_expert_reward_check'
params={'record_enabled':'true','static_scene_verified':'true','scenario_manifest':root+'/dataset/scenario_design/goal_behind_obstacle_v1/handoff_ready_v1_20261029/scenario_manifest.jsonl','materialization_index':root+'/dataset/scenario_design/goal_behind_obstacle_v1/handoff_ready_v1_20261029/materialization_index.json','scenario_instance_id':'CAND_235cea54a10f3b6d','world_path':root+'/dataset/scenario_design/generated_contact_v2/CAND_235cea54a10f3b6d/world.sdf','accepted_tick_topic':prefix+'/tick','result_topic':prefix+'/result','safety_event_topic':prefix+'/safety','episode_event_topic':prefix+'/episode','contact_topic':prefix+'/contact','observation_topic':prefix+'/observation','reward_scan_topic':prefix+'/scan','gazebo_pose_topic':'/world/nonexistent_expert_check/pose/info','successor_evaluation_delay_s':'0.05'}
args=[sys.executable,root+'/scripts/expert_transition_recorder.py','--authority','--ros-args']
for k,v in params.items():args.extend(['-p',f'{k}:={v}'])
log=open('/tmp/qbot_expert_authority_check.log','w');proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
rclpy.init();node=rclpy.create_node('expert_reward_test_driver')
q=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
episode=node.create_publisher(String,prefix+'/episode',q);tick=node.create_publisher(String,prefix+'/tick',q);sp=node.create_publisher(LaserScan,prefix+'/scan',qos_profile_sensor_data);op=node.create_publisher(QbotObservation,prefix+'/observation',qos_profile_sensor_data);results=[]
node.create_subscription(String,prefix+'/result',lambda m:results.append(parse_step_result(m.data)),q)
def spin(seconds):
 end=time.monotonic()+seconds
 while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
def publish(pub,data):
 msg=String();msg.data=data;pub.publish(msg)
def sensor(ns,distance):
 m=LaserScan();m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9;m.angle_min=-math.pi/2;m.angle_max=math.pi/2;m.angle_increment=math.pi/359;m.range_min=.08;m.range_max=6.;m.ranges=[distance]*360;sp.publish(m)
try:
 end=time.monotonic()+15
 while (episode.get_subscription_count()<1 or tick.get_subscription_count()<1 or sp.get_subscription_count()<1 or op.get_subscription_count()<1) and time.monotonic()<end:
  if proc.poll() is not None:raise RuntimeError('authority exited early')
  spin(.1)
 if episode.get_subscription_count()<1:raise RuntimeError('authority did not start')
 publish(episode,json.dumps({'event':'EPISODE_START','run_id':'functional-check','episode_id':1,'minimum_observation_source_stamp_ns':1000000000}));spin(.3)
 sensor(900000000,.19);spin(.2)
 publish(tick,encode_accepted_tick(identity={'run_id':'functional-check','episode_id':1,'step_id':0,'scenario_instance_id':'CAND_235cea54a10f3b6d','source_epoch_id':'test'},tick_start_ns=1,observation_source_stamp_ns=1100000000,goal_distance_m=1.0,nearest_depth_normalized=.5));spin(.2)
 msg=QbotObservation();msg.header.stamp.sec=1;msg.header.stamp.nanosec=200000000;msg.goal_distance_m=.96;msg.depth_sectors=[.5]*18;op.publish(msg);spin(.4)
 if results:raise RuntimeError('pre-reset scan was accepted')
 sensor(1150000000,.19);spin(.7)
 if len(results)!=1:raise RuntimeError(f'expected one result, got {len(results)}')
 r=results[0];c=r['reward_components']
 if abs(r['reward_total']-(-.4))>1e-5 or c['distance']!=-1 or c['laser_threshold_m']!=.2:raise RuntimeError(str(r))
 print(json.dumps({'status':'PASS','stale_scan_rejected':True,'result':r},sort_keys=True),flush=True)
finally:
 node.destroy_node();rclpy.shutdown();proc.terminate()
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:proc.kill();proc.wait()
 log.close()
