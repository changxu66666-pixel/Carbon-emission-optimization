"""An explicit boundary between shareable optimization and private case files."""
from dataclasses import asdict
from pathlib import Path
import json
import subprocess
import tempfile
from .common import SimulationResult


class CommandBackend:
    """Call a private simulation adapter without a shell.

    Command tokens must contain {request} and {response}; {workdir} is optional.
    The private adapter performs demand mapping, actual routing, SUMO/TraCI,
    MOVES/calibrated-activity export, and the three base constraint checks.
    """
    synthetic = False

    def __init__(self, command, run_directory, timeout_s=3600):
        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError("command must be a nonempty argument list, not shell text")
        joined = " ".join(command)
        if "{request}" not in joined or "{response}" not in joined:
            raise ValueError("command must include request and response file tokens")
        self.command = list(command)
        self.run_directory = Path(run_directory).resolve()
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s

    def evaluate(self, scenario, candidate, simulation_seed):
        workdir = Path(tempfile.mkdtemp(prefix=scenario+"_", dir=self.run_directory))
        request, response = workdir/"request.json", workdir/"response.json"
        payload = {"schema_version": 1, "scenario": scenario,
                   "simulation_seed": int(simulation_seed), "candidate": candidate}
        request.write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8")
        substitutions = {"request": str(request), "response": str(response),
                         "workdir": str(workdir)}
        # Replace only our named tokens: Windows paths may legitimately contain
        # braces in runtime directory names.
        command = []
        for token in self.command:
            for name, value in substitutions.items():
                token = token.replace("{"+name+"}", value)
            command.append(token)
        try:
            completed = subprocess.run(command, cwd=workdir, capture_output=True, text=True,
                                       timeout=self.timeout_s, shell=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"private simulation adapter timed out after {self.timeout_s}s") from exc
        if completed.returncode:
            raise RuntimeError(f"private simulation adapter exited {completed.returncode}: "
                               + completed.stderr[-400:])
        if not response.is_file():
            raise RuntimeError("adapter did not produce its response file")
        try:
            data = json.loads(response.read_text(encoding="utf-8-sig"))
            result = SimulationResult(**data)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"invalid simulation response: {exc}") from exc
        result.validate()
        return result

