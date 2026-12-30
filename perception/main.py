"""MCP control plane and ROS2 streaming ASR."""
import json
import logging
import os
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from audio_msgs.msg import AudioChunk
from std_msgs.msg import String
from plugins.asr import Recognizer, LANGS

class Stream(Node):
    def __init__(self):
        super().__init__('multilingual_asr')
        self.model = self.sub = self.pub = None
        self.lock = threading.RLock()
        self.control = threading.Lock()
        self.language = os.getenv('ASR_LANGUAGE','zh')
        self.reset()

    def reset(self):
        self.pre = deque(maxlen=6)
        self.buf = bytearray()
        self.quiet = 0

    def flush(self):
        if self.buf:
            audio = self.buf[:len(self.buf)-max(0,self.quiet-6400)]
            self.reset()
            text = self.model.decode(audio)
            if text:
                msg = String()
                msg.data = json.dumps(dict(text=text,status='success',language=self.language),ensure_ascii=False)
                self.pub.publish(msg)

    def receive(self, msg):
        with self.lock:
            if not self.pub:
                return
            pcm = bytes(msg.data)
            for i in range(0,len(pcm)-1,1024):
                chunk = pcm[i:i+1024]
                x = np.frombuffer(chunk,dtype='<i2').astype(np.float32)
                active = np.mean(x*x) > 24**2
                if not self.buf:
                    if not active:
                        self.pre.append(chunk)
                        continue
                    self.buf.extend(b''.join(self.pre))
                self.buf.extend(chunk)
                self.quiet = 0 if active else self.quiet+len(chunk)
                if self.quiet >= 32000 or len(self.buf) >= 30*32000:
                    self.flush()

    def stop(self):
        if self.sub is not None:
            self.destroy_subscription(self.sub)
            self.sub = None
        with self.lock:
            if self.pub is not None:
                self.flush()
                self.destroy_publisher(self.pub)
                self.pub = None
            self.reset()

    def call(self,args):
        with self.control:
            action = args.get('action','info')
            if action in ('stop','start'):
                self.stop()
            if action in ('config','start'):
                with self.lock:
                    lang = args.get('language') or self.language
                    if self.model is None:
                        self.model = Recognizer(lang)
                    else:
                        self.model.configure(lang)
                    self.language = self.model.language
            if action == 'start':
                self.topic = args['input_topic']
                self.pub = self.create_publisher(String,self.topic+'/asr',20)
                qos = QoSProfile(depth=1024,reliability=ReliabilityPolicy.BEST_EFFORT)
                self.sub = self.create_subscription(AudioChunk,self.topic,self.receive,qos)
            return dict(state='running' if self.sub else 'idle',language=self.language,
                        status='ok',output_topic=getattr(self,'topic','')+'/asr')

class Handler(BaseHTTPRequestHandler):
    def respond(self, body):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.respond({'status':'ok'})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        reply = dict(jsonrpc='2.0',id=req.get('id'))
        try:
            method = req['method']
            if method == 'tools/list':
                schema = dict(type='object',properties=dict(action=dict(type='string'),
                    input_topic=dict(type='string'),language=dict(type='string'),trigger_mode=dict(type='string')))
                result = dict(tools=[dict(name='asr',description='Offline multilingual speech recognition',inputSchema=schema)])
            elif method == 'tools/call':
                params = req['params']
                if params['name'] != 'asr':
                    raise ValueError('unknown tool')
                value = stream.call(params.get('arguments',{}))
                result = dict(content=[dict(type='text',text=json.dumps(value))],isError=False)
            elif method == 'initialize':
                result = dict(protocolVersion='2024-11-05',capabilities={'tools':{}},serverInfo=dict(name='perception',version='1.0'))
            else:
                result = {}
            reply['result'] = result
        except Exception as exc:
            logging.exception('ASR control error')
            reply['error'] = dict(code=-32603,message=str(exc))
        self.respond(reply)

if __name__ == '__main__':
    rclpy.init()
    stream = Stream()
    threading.Thread(target=rclpy.spin,args=(stream,),daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0',int(os.getenv('MCP_PORT','15720'))),Handler).serve_forever()
