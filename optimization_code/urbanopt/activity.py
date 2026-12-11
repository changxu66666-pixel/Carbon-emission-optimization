"""SUMO native class-specific edge activity aggregated over a fixed time window."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


@dataclass
class Activity:
    flow_veh_h: np.ndarray
    speed_kmh: np.ndarray
    mileage_veh_km: np.ndarray
    vkt_by_link: np.ndarray
    sampled_seconds: np.ndarray
    counts: np.ndarray
    durations_h: np.ndarray


def write_measurements(folder, class_type_ids, edge_ids, begin_s, end_s, period_s):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if len(class_type_ids) != 4 or any(not ids for ids in class_type_ids):
        raise ValueError("four nonempty class-to-SUMO-type lists required")
    files = [folder/f"activity_class_{k}.xml" for k in range(4)]
    root = ET.Element("additional")
    for k, path in enumerate(files):
        ET.SubElement(root, "edgeData", id=f"urbanopt_{k}", file=str(path.resolve()),
                      begin=str(begin_s), end=str(end_s), period=str(period_s),
                      vTypes=" ".join(class_type_ids[k]), edges=" ".join(edge_ids),
                      excludeEmpty="false", withInternal="false")
    output = folder/"measurements.add.xml"
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output, files


def read_activity(files, network, begin_s, end_s, period_s):
    if end_s <= begin_s or period_s <= 0 or len(files) != 4:
        raise ValueError("invalid activity window/files")
    nt, nl = int(np.ceil((end_s-begin_s)/period_s)), len(network.edge_ids)
    durations = np.array([min(period_s, end_s-begin_s-t*period_s)/3600
                          for t in range(nt)])
    seconds = np.zeros((nt, nl, 4))
    vkt, counts = seconds.copy(), seconds.copy()
    edge_index = {e: i for i, e in enumerate(network.edge_ids)}
    for k, file in enumerate(files):
        seen = set()
        for _, interval in ET.iterparse(file, events=("end",)):
            if interval.tag != "interval":
                continue
            begin, end = float(interval.get("begin")), float(interval.get("end"))
            t = int(round((begin-begin_s)/period_s))
            if not 0 <= t < nt or abs(begin-(begin_s+t*period_s)) > 1e-5:
                raise ValueError("unexpected measurement interval")
            if abs(end-min(begin_s+(t+1)*period_s, end_s)) > 1e-5 or t in seen:
                raise ValueError("duplicate or incomplete measurement interval")
            seen.add(t)
            for edge in interval.findall("edge"):
                edge_id = edge.get("id")
                if edge_id not in edge_index:
                    raise ValueError("unmapped edge in activity output")
                l = edge_index[edge_id]
                time = float(edge.get("sampledSeconds", 0))
                speed = float(edge.get("speed", 0))
                if time < 0 or (time > 0 and speed < 0):
                    raise ValueError("invalid native SUMO activity")
                seconds[t, l, k] = time
                vkt[t, l, k] = max(speed, 0)*time/1000
                counts[t, l, k] = float(edge.get("entered", 0))+float(edge.get("departed", 0))
            interval.clear()
        if seen != set(range(nt)):
            raise ValueError("missing SUMO measurement interval")
    # Edie space-time flow: distance / (road length * observation duration).
    flow = vkt / network.length_km[None, :, None] / durations[:, None, None]
    total_seconds, total_vkt = seconds.sum(axis=2), vkt.sum(axis=2)
    speed = np.broadcast_to(network.free_speed_kmh, total_seconds.shape).copy()
    np.divide(total_vkt*3600, total_seconds, out=speed, where=total_seconds > 0)
    return Activity(flow, speed, vkt.sum(axis=(0, 1)), vkt, seconds, counts, durations)
