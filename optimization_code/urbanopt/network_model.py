"""Road-network geometry and calibrated macroscopic traffic parameters."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
from .common import array


@dataclass
class RoadNetwork:
    edge_ids: list
    node_ids: list
    length_km: np.ndarray
    incidence: np.ndarray
    capacity_veh_h: np.ndarray
    free_speed_kmh: np.ndarray
    jam_density_veh_km: np.ndarray
    endpoints: dict
    lane_to_edge: dict

    @classmethod
    def read(cls, path, parameters):
        elements = [e for e in ET.parse(path).getroot().findall("edge")
                    if not e.get("id", "").startswith(":") and e.get("function") != "internal"]
        ids = [e.get("id") for e in elements]
        if not ids or set(parameters) != set(ids):
            raise ValueError("traffic_parameters must cover every external network edge exactly")
        nodes = sorted({e.get("from") for e in elements} | {e.get("to") for e in elements})
        indices = {n: i for i, n in enumerate(nodes)}
        incidence = np.zeros((len(nodes), len(ids)))
        lengths, capacities, free, jam, endpoints, lanes = [], [], [], [], {}, {}
        for i, e in enumerate(elements):
            lane_elements = e.findall("lane")
            if not lane_elements:
                raise ValueError("road has no lane: "+ids[i])
            lengths.append(np.mean([float(l.get("length")) for l in lane_elements])/1000)
            a, b = e.get("from"), e.get("to")
            incidence[indices[a], i] += 1
            incidence[indices[b], i] -= 1
            endpoints[ids[i]] = (a, b)
            lanes.update({l.get("id"): ids[i] for l in lane_elements})
            p = parameters[ids[i]]
            capacities.append(p["capacity_veh_h"])
            free.append(p["free_speed_kmh"])
            jam.append(p["jam_density_veh_km"])
        values = [array(v, name, (len(ids),), True) for v, name in
                  [(lengths, "length"), (capacities, "capacity"),
                   (free, "free speed"), (jam, "jam density")]]
        if any(np.any(v <= 0) for v in values):
            raise ValueError("positive network and calibrated traffic parameters required")
        return cls(ids, nodes, values[0], incidence, *values[1:], endpoints, lanes)

    def od_demand(self, records, begin_s, end_s, period_s):
        """Net vehicle OD demand by departure interval, outgoing minus incoming."""
        count = int(np.ceil((end_s-begin_s)/period_s))
        d = np.zeros((count, len(self.node_ids)))
        node_index = {n: i for i, n in enumerate(self.node_ids)}
        for record in records:
            depart = float(record["depart"])
            if not begin_s <= depart < end_s:
                continue
            t = min(int((depart-begin_s)//period_s), count-1)
            origin = self.endpoints[record["edges"][0]][0]
            destination = self.endpoints[record["edges"][-1]][1]
            hours = (min(begin_s+(t+1)*period_s, end_s)-(begin_s+t*period_s))/3600
            d[t, node_index[origin]] += 1/hours
            d[t, node_index[destination]] -= 1/hours
        return d
