import re
import os
import fire
import stim
import sinter
from glob import glob
from tqdm import tqdm


def main(num_workers: int, noise_model: str = "uniform_depolarizing"):

    stim_path_dir = os.path.join(os.path.dirname(__file__), "circuit", noise_model)
    stim_path_list = glob(os.path.join(stim_path_dir, "*.stim"))

    sinter_tasks = []
    pattern = r"s_gate_(.+)_d(\d+)_p([\d.eE+-]+)_([^.]+)\.stim$"

    for stim_path in tqdm(stim_path_list):
        filename = os.path.basename(stim_path)
        match = re.search(pattern, filename)
        if not match:
            continue

        gate_name, d, p, noise = match.groups()
        d = int(d)
        p = float(p)

        if p < 5e-4 and d > 5:
            continue

        method, basis = gate_name.rsplit("_", 1)
        is_idling = method.startswith("idling_")

        circuit = stim.Circuit.from_file(stim_path)

        task = sinter.Task(
            circuit=circuit,
            detector_error_model=circuit.detector_error_model(decompose_errors=True),
            json_metadata={
                "gate": gate_name,
                "method": method,
                "basis": basis,
                "idling": is_idling,
                "d": d,
                "p": p,
                "noise_model": noise,
            },
        )
        sinter_tasks.append(task)

    save_dir = os.path.join(os.path.dirname(__file__), "csv")
    os.makedirs(save_dir, exist_ok=True)

    _ = sinter.collect(
        tasks=sinter_tasks,
        num_workers=num_workers,
        print_progress=True,
        decoders=["pymatching"],
        max_shots=100_000_000_000,
        max_errors=1000,
        save_resume_filepath=os.path.join(
            save_dir, f"s_gate_simulation_{noise_model}.csv"
        ),
    )


if __name__ == "__main__":
    fire.Fire(main)
