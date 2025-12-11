#!/usr/bin/env python3
#################################################################################
# Copyright 2019 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#################################################################################
#
# Authors: Ryan Shim, Gilbert, ChanHyeong Lee
# Modified: RViz Goal Listener

import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile

from geometry_msgs.msg import PoseStamped
from turtlebot3_msgs.srv import Goal


class RVizGoalListener(Node):
    """
    Node yang mendengarkan goal dari RViz (2D Nav Goal) dan mengirimnya 
    ke dqn_gazebo untuk mengubah posisi goal.
    
    Cara menggunakan:
    1. Jalankan node ini: ros2 run turtlebot3_dqn dqn_rviz_goal
    2. Di RViz, klik "2D Nav Goal" button di toolbar
    3. Klik di map untuk set goal baru
    4. Goal akan otomatis di-spawn di posisi tersebut
    """

    def __init__(self):
        super().__init__('rviz_goal_listener')
        
        qos = QoSProfile(depth=10)
        
        # Subscribe ke goal dari RViz (2D Nav Goal publisher ke topic ini)
        self.goal_subscriber = self.create_subscription(
            PoseStamped,
            '/goal_pose',  # RViz 2D Nav Goal publisher ke topic ini
            self.goal_callback,
            qos
        )
        
        # Client untuk call service ke dqn_gazebo
        self.goal_service_client = self.create_client(Goal, 'set_goal_pose')
        
        self.get_logger().info('RViz Goal Listener started')
        self.get_logger().info('Use "2D Nav Goal" button in RViz to set goal position')

    def goal_callback(self, msg: PoseStamped):
        """
        Callback ketika goal diterima dari RViz
        """
        goal_x = msg.pose.position.x
        goal_y = msg.pose.position.y
        
        self.get_logger().info(f'📍 Goal received from RViz: x={goal_x:.2f}, y={goal_y:.2f}')
        
        # Send goal ke dqn_gazebo via service call
        self.send_goal_to_gazebo(goal_x, goal_y)

    def send_goal_to_gazebo(self, goal_x: float, goal_y: float):
        """
        Mengirim goal ke dqn_gazebo service
        """
        # Tunggu service tersedia
        while not self.goal_service_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn('Waiting for set_goal_pose service...')
        
        # Buat request
        request = Goal.Request()
        request.pose_x = float(goal_x)
        request.pose_y = float(goal_y)
        
        try:
            # Call service async
            future = self.goal_service_client.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            
            if future.result() is not None:
                result = future.result()
                if result.success:
                    self.get_logger().info(
                        f'✓ Goal set successfully at ({goal_x:.2f}, {goal_y:.2f})'
                    )
                else:
                    self.get_logger().error(f'Failed to set goal')
            else:
                self.get_logger().error(f'Service call failed: {future.exception()}')
                
        except Exception as e:
            self.get_logger().error(f'Error calling set_goal_pose: {e}')


def main(args=None):
    rclpy.init(args=args if args else sys.argv)
    
    try:
        node = RVizGoalListener()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()