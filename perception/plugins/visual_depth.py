"""ROS2 and MCP front obstacle distance plugin."""
import json
import threading
import time
import uuid
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from plugins.range_net import RangeNet, encode
from plugins.image_input import load_image_bytes, BadInput
from utils.ros_lifecycle import dispose_node


class Camera(Node):
    def __init__(self, topic, net):
        super().__init__("visual_depth_" + uuid.uuid4().hex[:12])
        self.net = net
        self.summary = self.create_publisher(String, topic + "/visual_depth_summary", 5)
        self.depth = self.create_publisher(CompressedImage, topic + "/visual_depth", 2)
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sub = self.create_subscription(CompressedImage, topic, self.receive, qos)

    def receive(self, msg):
        answer = String()
        try:
            result, depth = self.net.infer(msg.data)
            if self.depth.get_subscription_count():
                image = CompressedImage()
                image.header = msg.header
                image.format = "16UC1; compressedDepth zlib"
                image.data = encode(depth)
                self.depth.publish(image)
            result["timestamp"] = time.time()
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        answer.data = json.dumps(result, allow_nan=False)
        self.summary.publish(answer)


class VideoDepthPerceptionPlugin:
    PREFIX = "visual_depth"
    ALIASES = ("vdp",)

    def __init__(self, plugin_cfg, namespace, executor):
        self.cfg, self.executor = plugin_cfg, executor
        self.net = RangeNet()
        self.nodes = {}
        self.lock = threading.RLock()

    def get_tools(self):
        return [{"name": self.PREFIX, "description": "Metric front obstacle distance",
                 "inputSchema": {"type": "object", "properties": {
                     key: {"type": "string"} for key in ("action", "input_topic", "image_path", "url")}},
                 "topic_in": [{"format": "image/jpeg"}],
                 "topic_out": [{"format": "image/depth-zlib"}, {"format": "data/json"}]}]

    def shutdown(self):
        self.dispatch(self.PREFIX, {"action": "stop"})

    def dispatch(self, name, args):
        action = args.get("action", "info" if name == self.PREFIX else name)
        if action in ("recognize_by_photo", "recognize_by_url"):
            try:
                content, _ = load_image_bytes(args, self.cfg)
                return self.net.infer(content)[0]
            except BadInput as exc:
                return exc.as_result()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        with self.lock:
            topic = args.get("input_topic") or next(iter(args.get("input_topics") or []), "")
            key = args.get("instance_id") or topic
            if action == "start" and topic:
                if key in self.nodes and self.nodes[key][0] != topic:
                    dispose_node(self.executor, self.nodes.pop(key)[1])
                if key not in self.nodes:
                    node = Camera(topic, self.net)
                    self.executor.add_node(node)
                    self.nodes[key] = (topic, node)
            elif action == "stop":
                for k in list(self.nodes):
                    if not key or key == k or topic == self.nodes[k][0]:
                        dispose_node(self.executor, self.nodes.pop(k)[1])
            elif action not in ("start", "config", "info", "status"):
                return None
            return {"ok": True, "state": "running" if self.nodes else "ready",
                    "input": topic, "depth_topic": topic + "/visual_depth",
                    "summary_topic": topic + "/visual_depth_summary"}
