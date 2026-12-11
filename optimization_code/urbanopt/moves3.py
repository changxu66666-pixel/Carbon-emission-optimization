"""MOVES 3.0.1 operating modes, project inputs and native Inventory execution."""
from collections import defaultdict, deque
from pathlib import Path
import csv
import json
import math
import os
import re
import subprocess
import uuid
import xml.etree.ElementTree as ET
import numpy as np


def identifier(name):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
        raise ValueError("invalid database/table identifier")
    return chr(96)+name+chr(96)


def operating_mode(speed_m_s, acceleration_m_s2, previous_accelerations, grade_percent,
                   physics, bins):
    """MOVES operatingMode thresholds and source-specific VSP/STP physics."""
    if not np.isfinite([speed_m_s, acceleration_m_s2, grade_percent]).all() or speed_m_s < 0:
        raise ValueError("invalid trajectory")
    mass, fixed = float(physics["source_mass_tonne"]), float(physics["fixed_mass_tonne"])
    if min(mass, fixed) <= 0:
        raise ValueError("positive MOVES source mass and fixed mass factor required")
    grade_acc = 9.80665*math.sin(math.atan(grade_percent/100))
    accel_mph_s = (acceleration_m_s2+grade_acc)/.44704
    braking = next(b for b in bins if int(b["opModeID"]) == 0)
    threshold_1, threshold_3 = float(braking["brakeRate1Sec"]), float(braking["brakeRate3Sec"])
    history = list(previous_accelerations)[-2:]
    if accel_mph_s <= threshold_1 or (len(history) == 2 and accel_mph_s < threshold_3
                                     and all(a < threshold_3 for a in history)):
        return 0, accel_mph_s
    mph = speed_m_s/.44704
    if mph < float(next(b for b in bins if int(b["opModeID"]) == 1)["speedUpper"]):
        return 1, accel_mph_s
    v = speed_m_s
    power = (float(physics["rolling_term_A"])*v
             + float(physics["rotating_term_B"])*v*v
             + float(physics["drag_term_C"])*v*v*v
             + mass*v*(acceleration_m_s2+grade_acc))/fixed
    def inside(value, lower, upper):
        return (lower is None or value >= float(lower)) and (upper is None or value < float(upper))
    matches = [int(b["opModeID"]) for b in bins if 1 < int(b["opModeID"]) < 100
               and inside(mph, b.get("speedLower"), b.get("speedUpper"))
               and inside(power, b.get("VSPLower"), b.get("VSPUpper"))]
    if len(matches) != 1:
        raise ValueError(f"MOVES operating-mode lookup returned {len(matches)} bins")
    return matches[0], accel_mph_s


class ModeCollector:
    def __init__(self, physics, bins, edge_ids, begin_s, end_s, period_s):
        if len(physics) != 4:
            raise ValueError("four class physics dictionaries required")
        self.physics, self.bins, self.edges = physics, bins, set(edge_ids)
        self.begin, self.end, self.period = begin_s, end_s, period_s
        self.seconds = defaultdict(float)
        self.vehicle_ids = defaultdict(set)
        self.history = defaultdict(lambda: deque(maxlen=2))

    def add(self, time_s, vehicle_id, k, edge, speed, acceleration, step_s, grade_percent=0):
        mode, a = operating_mode(speed, acceleration, self.history[vehicle_id],
                                 grade_percent, self.physics[k], self.bins)
        self.history[vehicle_id].append(a)
        if self.begin <= time_s < self.end and edge in self.edges:
            interval = int((time_s-self.begin)//self.period)
            self.seconds[(interval, edge, k, mode)] += min(
                step_s, self.end-time_s)
            self.vehicle_ids[(interval, edge, k)].add(vehicle_id)

    def fractions(self, interval, edge, k):
        values = {mode: seconds for (t, road, cls, mode), seconds in self.seconds.items()
                  if t == interval and road == edge and cls == k}
        total = sum(values.values())
        return {mode: seconds/total for mode, seconds in values.items()} if total > 0 else {}


class Moves3Runner:
    """Run class/time-specific jobs against newly cloned project databases."""
    def __init__(self, settings):
        self.s = settings
        if settings.get("version") != "3.0.1":
            raise ValueError("this study selects MOVES 3.0.1")
        self.template = ET.parse(settings["runspec_template"])
        if self.template.getroot().get("version", "").upper() != "MOVES3.0.1":
            raise ValueError("provide a MOVES3.0.1 RunSpec")
        if self.template.find("modeldomain").get("value").upper() != "PROJECT":
            raise ValueError("MOVES project domain required")
        if self.template.find("modelscale").get("value").upper() != "INV":
            raise ValueError("MOVES Inventory mode required")
        self.source_types = [int(v) for v in settings["class_source_type_ids"]]
        if len(self.source_types) != 4 or len(settings["class_template_databases"]) != 4:
            raise ValueError("four source IDs and four class-specific template databases required")
        self.prefix = settings.get("database_prefix", "urbanopt")
        identifier(self.prefix)

    def connect(self):
        import pymysql
        credentials = dict(self.s["database"])
        password_env = credentials.pop("password_env")
        if password_env not in os.environ:
            raise ValueError("set the configured database password environment variable")
        credentials["password"] = os.environ[password_env]
        credentials.setdefault("charset", "utf8mb4")
        return pymysql.connect(**credentials)

    def operating_bins(self):
        database = identifier(self.s["default_database"])
        with self.connect() as connection, connection.cursor() as c:
            c.execute(f"SELECT opModeID,VSPLower,VSPUpper,speedLower,speedUpper,"
                      f"brakeRate1Sec,brakeRate3Sec FROM {database}.operatingMode WHERE opModeID < 100")
            names = [r[0] for r in c.description]
            return [dict(zip(names, row)) for row in c.fetchall()]

    @staticmethod
    def clone_database(connection, source, destination):
        src, dst = identifier(source), identifier(destination)
        with connection.cursor() as c:
            c.execute(f"CREATE DATABASE {dst}")
            c.execute(f"SHOW FULL TABLES FROM {src} WHERE Table_type='BASE TABLE'")
            tables = [row[0] for row in c.fetchall()]
            if not tables:
                raise ValueError("empty MOVES input template database")
            for name in tables:
                table = identifier(name)
                c.execute(f"CREATE TABLE {dst}.{table} LIKE {src}.{table}")
                c.execute(f"INSERT INTO {dst}.{table} SELECT * FROM {src}.{table}")
        connection.commit()

    @staticmethod
    def replace_rows(connection, database, table, rows):
        db, tbl = identifier(database), identifier(table)
        with connection.cursor() as c:
            c.execute(f"DELETE FROM {db}.{tbl}")
            if rows:
                columns = list(rows[0])
                if any(set(row) != set(columns) for row in rows):
                    raise ValueError("inconsistent MOVES input rows")
                sql = (f"INSERT INTO {db}.{tbl} ("+",".join(identifier(n) for n in columns)
                       +") VALUES ("+",".join(["%s"]*len(columns))+")")
                c.executemany(sql, [[row[n] for n in columns] for row in rows])
        connection.commit()

    def input_rows(self, activity, network, modes, interval, k):
        links, source_rows, mode_rows = [], [], []
        hour_day, source = int(self.s["hour_day_ids"][interval]), self.source_types[k]
        for l, edge in enumerate(network.edge_ids):
            if activity.sampled_seconds[interval, l, k] <= 0:
                continue
            link, p = l+1, self.s["link_attributes"][edge]
            distance = float(activity.vkt_by_link[interval, l, k])
            # Match observed distance AND vehicle-hours in the MOVES activity.
            # A zero-distance observation is represented as a zero-length idle
            # queue link with equivalent average vehicle population.
            volume = (float(activity.flow_veh_h[interval, l, k]) if distance > 0 else
                      float(activity.sampled_seconds[interval, l, k]/3600
                            / activity.durations_h[interval]))
            class_speed = activity.vkt_by_link[interval, l, k]*3600/activity.sampled_seconds[interval, l, k]
            links.append(dict(linkID=link, countyID=int(p["countyID"]), zoneID=int(p["zoneID"]),
                              roadTypeID=int(p["roadTypeID"]),
                              linkLength=float(network.length_km[l]/1.609344) if distance > 0 else 0.,
                              linkVolume=volume, linkAvgSpeed=float(class_speed/1.609344),
                              linkDescription=edge, linkAvgGrade=float(p["grade_percent"])))
            source_rows.append(dict(linkID=link, sourceTypeID=source, sourceTypeHourFraction=1.))
            fractions = modes.fractions(interval, edge, k)
            if not fractions:
                raise ValueError("missing trajectory-derived operating modes on an occupied link")
            for process in self.s["pol_process_ids"]:
                for mode, fraction in fractions.items():
                    mode_rows.append(dict(sourceTypeID=source, hourDayID=hour_day, linkID=link,
                                          polProcessID=int(process), opModeID=mode,
                                          opModeFraction=float(fraction)))
        return {"link": links, "linkSourceTypeHour": source_rows, "opModeDistribution": mode_rows}

    def prepare_runspec(self, path, input_db, output_db, interval, k):
        tree = ET.ElementTree(ET.fromstring(ET.tostring(self.template.getroot())))
        root = tree.getroot()
        if root.find("scaleinputdatabase") is None:
            raise ValueError("project RunSpec needs scaleinputdatabase")
        root.find("scaleinputdatabase").set("databasename", input_db)
        root.find("outputdatabase").set("databasename", output_db)
        server = self.s.get("database", {}).get("host", "localhost")
        root.find("scaleinputdatabase").set("servername", server)
        root.find("outputdatabase").set("servername", server)
        hour_day = int(self.s["hour_day_ids"][interval])
        hour = hour_day//10
        day = root.find("timespan/day")
        if day is None:
            day = ET.SubElement(root.find("timespan"), "day")
        day.set("id", str(hour_day % 10))
        for tag in ("beginhour", "endhour"):
            root.find("timespan/"+tag).set("id", str(hour))
        selections = root.find("onroadvehicleselections")
        keep = [e for e in list(selections) if int(e.get("sourcetypeid")) == self.source_types[k]]
        if not keep:
            raise ValueError("class source type is absent from the MOVES3 RunSpec")
        selections[:] = keep
        associations = root.find("pollutantprocessassociations")
        for e in list(associations):
            if int(e.get("pollutantkey")) != 98 or int(e.get("processkey")) != 1:
                associations.remove(e)
        if len(associations) == 0:
            raise ValueError("RunSpec must include pollutant 98, running exhaust process 1")
        factors = root.find("outputfactors")
        if factors is None or factors.find("massfactors") is None:
            raise ValueError("RunSpec mass output units required")
        factors.find("massfactors").set("units", "Kilograms")
        factors.find("massfactors").set("selected", "true")
        factors.find("distancefactors").set("units", "Kilometers")
        factors.find("distancefactors").set("selected", "true")
        root.find("geographicoutputdetail").set("description", "LINK")
        tree.write(path, encoding="utf-8", xml_declaration=True)

    def run(self, activity, network, modes, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        mass = np.zeros_like(activity.vkt_by_link)
        for t in range(mass.shape[0]):
            if abs(activity.durations_h[t]-1.) > 1e-9:
                raise ValueError("native MOVES3 Inventory uses full one-hour bins")
            for k in range(4):
                rows = self.input_rows(activity, network, modes, t, k)
                if not rows["link"]:
                    continue
                token = uuid.uuid4().hex[:14]
                input_db, output_db = f"{self.prefix}_{token}_in", f"{self.prefix}_{token}_out"
                job = folder/f"hour_{t}_class_{k}"
                job.mkdir(exist_ok=True)
                for table, records in rows.items():
                    with (job/(table+".csv")).open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(records[0]))
                        writer.writeheader()
                        writer.writerows(records)
                with self.connect() as connection:
                    self.clone_database(connection, self.s["class_template_databases"][k], input_db)
                    with connection.cursor() as c:
                        c.execute(f"CREATE DATABASE {identifier(output_db)}")
                        c.execute(f"SHOW TABLES FROM {identifier(input_db)}")
                        tables = {str(row[0]).lower(): str(row[0]) for row in c.fetchall()}
                        for stale in ("driveschedulesecondlink", "linkaveragespeed"):
                            if stale in tables:
                                c.execute(f"DELETE FROM {identifier(input_db)}.{identifier(tables[stale])}")
                    for table, records in rows.items():
                        self.replace_rows(connection, input_db, table, records)
                runspec = job/"candidate.mrs"
                self.prepare_runspec(runspec, input_db, output_db, t, k)
                command = [str(v).replace("{runspec}", str(runspec.resolve())) for v in self.s["ant_command"]]
                if not any(str(runspec.resolve()) in v for v in command):
                    raise ValueError("ant_command must include a {runspec} token")
                env = os.environ.copy()
                env.update(self.s.get("environment", {}))
                try:
                    result = subprocess.run(command, cwd=self.s["installation_directory"], env=env,
                                            shell=False, capture_output=True, text=True,
                                            timeout=self.s.get("timeout_s", 7200))
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("MOVES3 execution timed out") from exc
                (job/"moves.log").write_text(result.stdout+"\n"+result.stderr, encoding="utf-8")
                if result.returncode:
                    raise RuntimeError("MOVES3 execution failed; inspect moves.log")
                with self.connect() as connection, connection.cursor() as c:
                    c.execute(f"SELECT linkID,SUM(emissionQuant) FROM {identifier(output_db)}.movesoutput "
                              "WHERE pollutantID=98 AND processID=1 GROUP BY linkID")
                    results = c.fetchall()
                if not results:
                    raise RuntimeError("MOVES3 produced no CO2e running Inventory records")
                expected, found = {r["linkID"] for r in rows["link"]}, set()
                for link, value in results:
                    link, value = int(link), float(value)
                    if link not in expected or value < 0 or not np.isfinite(value):
                        raise RuntimeError("invalid or unmapped MOVES3 mass output")
                    mass[t, link-1, k] = value
                    found.add(link)
                if found != expected:
                    raise RuntimeError("missing link-level MOVES3 Inventory outputs")
                (job/"databases.json").write_text(json.dumps(
                    {"input": input_db, "output": output_db}, indent=2), encoding="utf-8")
        return mass
