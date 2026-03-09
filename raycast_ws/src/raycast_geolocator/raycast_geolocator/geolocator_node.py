import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, NavSatFix, Imu
from std_msgs.msg import Float64
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

import numpy as np
import cv2
import math
import threading
import random
import csv

from ultralytics import YOLO

from bokeh.plotting import figure
from bokeh.models import ColumnDataSource, WMTSTileSource
from bokeh.server.server import Server
from bokeh.layouts import column


class PersonLocalizationNode(Node):

    def __init__(self):
        super().__init__('person_localization_node')
        # ADD THESE TWO LINES inside __init__ (after heading_deg initialization)

        self.lat_offset = -0.000013548891095
        self.lon_offset =  0.0000017816108

        self.model = YOLO("yolov8x.pt")
        self.conf_thresh = 0.652
        self.cluster_threshold_m = 2.0

        self.csv_path = "clustered_persons.csv"
        self.init_csv()

        mavros_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Camera intrinsics
        self.fx = 393.12779563
        self.fy = 394.76440916
        self.cx = 321.48263787
        self.cy = 241.58044155

        self.bridge = CvBridge()

        self.current_gps = None
        self.altitude = None
        self.roll = 0.0
        self.pitch = 0.0
        self.heading_deg = 0.0

        self.latest_frame = None
        self.frame_lock = threading.Lock()

        self.drone_path = []
        self.clusters = []

        # -------- Ground Truth --------
        self.ground_truth_points = [
            (28.7536550, 77.1154321),
            (28.7537923, 77.1155179),
            (28.7538455, 77.1155782),
            (28.7538035, 77.1157001),
            (28.7537660, 77.1157015),
            (28.7537247, 77.1157242),
            (28.7536684, 77.1157069),
            (28.7536823, 77.1156287),
            (28.7537385, 77.1156020),
            (28.7537528, 77.1155506),
            (28.7536599, 77.1155619),
            (28.7535772, 77.1155466),
            (28.7535750, 77.1156057)
        ]

        # Subscribers
        self.create_subscription(Image,
                                 '/camera/camera/color/image_raw',
                                 self.image_callback,
                                 10)

        self.create_subscription(NavSatFix,
                                 '/mavros/global_position/global',
                                 self.gps_callback,
                                 mavros_qos)

        self.create_subscription(Float64,
                                 '/mavros/global_position/rel_alt',
                                 self.alt_callback,
                                 mavros_qos)

        self.create_subscription(Float64,
                                 '/mavros/global_position/compass_hdg',
                                 self.compass_callback,
                                 mavros_qos)

        self.create_subscription(Imu,
                                 '/mavros/imu/data',
                                 self.imu_callback,
                                 mavros_qos)

        self.vis_pub = self.create_publisher(
            Image,
            '/detected_person/visualization',
            10
        )

        threading.Thread(target=self.detection_loop, daemon=True).start()
        threading.Thread(target=self.start_bokeh_server, daemon=True).start()

        self.get_logger().info("FULL FINAL VERSION RUNNING")

    # ================= CSV =================

    def init_csv(self):
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["person_id", "avg_lat", "avg_lon", "r", "g", "b"])

    def log_cluster(self, cluster):
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            b,g,r = cluster["color"]
            writer.writerow([
                cluster["id"],
                cluster["avg_lat"],
                cluster["avg_lon"],
                r,g,b
            ])

    # ================= CLUSTERING =================

    def haversine_m(self, lat1, lon1, lat2, lon2):
        R = 6371000
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)

        a = (math.sin(dphi/2)**2 +
             math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2)

        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return R * c

    def update_clusters(self, lat, lon):

    # Try to match existing person using AVERAGED position
            for cluster in self.clusters:
            
                dist = self.haversine_m(
                    lat, lon,
                    cluster["avg_lat"], cluster["avg_lon"]
                )

                if dist < self.cluster_threshold_m:

                    # Update running average
                    cluster["count"] += 1

                    cluster["avg_lat"] = (
                        (cluster["avg_lat"] * (cluster["count"] - 1)) + lat
                    ) / cluster["count"]

                    cluster["avg_lon"] = (
                        (cluster["avg_lon"] * (cluster["count"] - 1)) + lon
                    ) / cluster["count"]

                    self.log_cluster(cluster)

                    return cluster

            # No match → create new person
            color = (
                random.randint(50,255),
                random.randint(50,255),
                random.randint(50,255)
            )

            new_cluster = {
                "id": len(self.clusters),
                "count": 1,
                "avg_lat": lat,
                "avg_lon": lon,
                "color": color
            }

            self.clusters.append(new_cluster)
            self.log_cluster(new_cluster)

            return new_cluster

    # ================= BOKEH =================

    def start_bokeh_server(self):

        def bk_app(doc):

            self.drone_source = ColumnDataSource(data=dict(x=[], y=[]))
            self.detect_source = ColumnDataSource(data=dict(x=[], y=[], color=[]))
            self.gt_source = ColumnDataSource(data=dict(x=[], y=[]))

            p = figure(x_axis_type="mercator",
                       y_axis_type="mercator",
                       width=900,
                       height=700)

            tile_url = (
                "https://services.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/{Z}/{Y}/{X}"
            )

            p.add_tile(WMTSTileSource(url=tile_url))

            p.line('x','y',source=self.drone_source,line_width=3,color='blue')
            p.circle('x','y',source=self.detect_source,size=10,color='color')
            p.circle('x','y',source=self.gt_source,size=10,color='black')

            doc.add_root(column(p))
            doc.add_periodic_callback(self.update_bokeh, 500)

        server = Server({'/': bk_app}, port=5006)
        server.start()
        server.io_loop.start()

    def update_bokeh(self):

        if self.current_gps is None:
            return

        # Drone path
        x_path,y_path=[],[]
        for lat,lon in self.drone_path:
            x,y=self.latlon_to_mercator(lat,lon)
            x_path.append(x)
            y_path.append(y)

        self.drone_source.data=dict(x=x_path,y=y_path)

        # Clusters
        x_det,y_det,colors=[],[],[]
        for cluster in self.clusters:
            x,y=self.latlon_to_mercator(cluster["avg_lat"],
                                        cluster["avg_lon"])
            x_det.append(x)
            y_det.append(y)

            b,g,r=cluster["color"]
            colors.append(f"#{r:02x}{g:02x}{b:02x}")

        self.detect_source.data=dict(x=x_det,y=y_det,color=colors)

        # Ground truth
        x_gt,y_gt=[],[]
        for lat,lon in self.ground_truth_points:
            x,y=self.latlon_to_mercator(lat,lon)
            x_gt.append(x)
            y_gt.append(y)

        self.gt_source.data=dict(x=x_gt,y=y_gt)

    def latlon_to_mercator(self, lat, lon):
        k = 6378137
        x = lon * (k * math.pi / 180.0)
        y = math.log(math.tan((90 + lat) * math.pi / 360.0)) * k
        return x, y

    # ================= ROS CALLBACKS =================

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg,'bgr8')
        with self.frame_lock:
            self.latest_frame = frame

    def gps_callback(self, msg):
        self.current_gps = msg
        self.drone_path.append((msg.latitude,msg.longitude))

    def alt_callback(self,msg):
        self.altitude = msg.data + 0.4

    def compass_callback(self,msg):
        self.heading_deg = msg.data

    def imu_callback(self,msg):
        q=msg.orientation
        quat=np.array([q.x,q.y,q.z,q.w])
        norm=np.linalg.norm(quat)
        if norm<1e-6: return
        quat/=norm
        x,y,z,w=quat
        sinp=2.0*(w*y - z*x)
        self.pitch=math.asin(max(-1.0,min(1.0,sinp)))
        self.roll=math.atan2(
            2.0*(w*x + y*z),
            1.0 - 2.0*(x*x + y*y)
        )

    # ================= RAYCAST =================

    def pixel_to_gps(self,u,v):

        X=(u-self.cx)/self.fx
        Y=(v-self.cy)/self.fy
        Z=1.0

        ray=np.array([X,Y,Z])
        ray/=np.linalg.norm(ray)

        R_body_cam=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        ray_body=R_body_cam@ray

        cr,sr=math.cos(self.roll),math.sin(self.roll)
        cp,sp=math.cos(self.pitch),math.sin(self.pitch)

        heading_rad=-math.radians(self.heading_deg)
        cy,sy=math.cos(heading_rad),math.sin(heading_rad)

        R_roll=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
        R_pitch=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
        R_yaw=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])

        R_world=R_yaw@R_pitch@R_roll
        ray_world=R_world@ray_body

        if ray_world[2]<=0: return None

        scale=self.altitude/ray_world[2]
        north=ray_world[0]*scale
        east=ray_world[1]*scale

        lat_rad=math.radians(self.current_gps.latitude)

        meters_per_deg_lat=111132.92 - 559.82*math.cos(2*lat_rad)
        meters_per_deg_lon=111412.84*math.cos(lat_rad)

        dLat=north/meters_per_deg_lat
        dLon=east/meters_per_deg_lon

        raw_lat = self.current_gps.latitude + dLat
        raw_lon = self.current_gps.longitude + dLon

        # ---- APPLY GLOBAL OFFSET CORRECTION ----
        corrected_lat = raw_lat + self.lat_offset
        corrected_lon = raw_lon + self.lon_offset

        return corrected_lat, corrected_lon
    # ================= DETECTION LOOP =================

    def detection_loop(self):

        while rclpy.ok():

            if self.latest_frame is None: continue
            if self.current_gps is None or self.altitude is None: continue

            with self.frame_lock:
                frame=self.latest_frame.copy()

            h,w=frame.shape[:2]
            nadir=(w//2,h//2)

            results=self.model(frame,
                               imgsz=640,
                               conf=self.conf_thresh,
                               verbose=False)

            for r in results:
                for box in r.boxes:

                    if int(box.cls[0])!=0: continue

                    x1,y1,x2,y2=box.xyxy[0].cpu().numpy()
                    conf=float(box.conf[0])

                    cx=int((x1+x2)/2)
                    cy=int(y2)

                    gps=self.pixel_to_gps(cx,cy)
                    if gps is None: continue

                    lat,lon=gps
                    cluster=self.update_clusters(lat,lon)

                    color=cluster["color"]

                    cv2.rectangle(frame,
                                  (int(x1),int(y1)),
                                  (int(x2),int(y2)),
                                  color,2)

                    cv2.line(frame,
                             nadir,
                             (cx,cy),
                             color,1)

                    label=f"{conf:.2f} | {cluster['avg_lat']:.6f},{cluster['avg_lon']:.6f}"

                    cv2.putText(frame,label,
                                (int(x1),int(y1)-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.4,color,1)

            telemetry=[
                f"Roll: {math.degrees(self.roll):.1f}",
                f"Pitch: {math.degrees(self.pitch):.1f}",
                f"Heading: {self.heading_deg:.1f}",
                f"Alt: {self.altitude:.1f}"
            ]

            y_offset=25
            for text in telemetry:
                cv2.putText(frame,text,(10,y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,(255,255,255),2)
                y_offset+=25

            vis_msg=self.bridge.cv2_to_imgmsg(frame,'bgr8')
            self.vis_pub.publish(vis_msg)


def main(args=None):
    rclpy.init(args=args)
    node=PersonLocalizationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__=='__main__':
    main()