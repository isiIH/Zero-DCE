from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("ip", default_value="192.168.1.209"),
        DeclareLaunchArgument("port", default_value="9876"),
        DeclareLaunchArgument("iface", default_value="eth0"),
        DeclareLaunchArgument("dce_weights", default_value="Zero-DCE++/checkpoints/best_model_dce_net_ext.pth"),
        DeclareLaunchArgument("use_yolo", default_value="false"),
        DeclareLaunchArgument("yolo_engine", default_value="yolo11n.engine"),
        DeclareLaunchArgument("only_exdark_classes", default_value="false"),
        DeclareLaunchArgument("conf", default_value="0.25"),
        DeclareLaunchArgument("sf", default_value="12"),
        DeclareLaunchArgument("webcam", default_value="false"),

        Node(
            package="rerun_vis",
            executable="go2_vis",
            name="go2_vis",
            output="screen",
            parameters=[{
                "ip": LaunchConfiguration("ip"),
                "port": LaunchConfiguration("port"),
                "iface": LaunchConfiguration("iface"),
                "dce_weights": LaunchConfiguration("dce_weights"),
                "use_yolo": LaunchConfiguration("use_yolo"),
                "yolo_engine": LaunchConfiguration("yolo_engine"),
                "only_exdark_classes": LaunchConfiguration("only_exdark_classes"),
                "conf": LaunchConfiguration("conf"),
                "sf": LaunchConfiguration("sf"),
                "webcam": LaunchConfiguration("webcam"),
            }],
        ),
    ])