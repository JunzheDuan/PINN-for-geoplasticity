"""Train one manuscript case with the elasto-plastic PINN."""

import argparse
import time as timelib

from function import PINNTrainer, save_object
from combnet_initializer import initialize_model, load_case_namespace, make_postprocess_data


def train_time_step(trainer, time_value, previous_time):
    """Run one PINN optimization cycle."""
    trainer.fit(time_value, previous_time)
    print("*************************************************")
    print("Time is t =", time_value, "s")
    print("*************************************************")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        nargs="?",
        default="case1",
        choices=[f"case{index}" for index in range(1, 12)],
        help="manuscript case to train (default: case1)",
    )
    numerical_case = parser.parse_args().case
    globals().update(load_case_namespace(numerical_case))

    time_list = [round(value, 2) for value in time_list]
    model_context = initialize_model(globals(), training=True, time=0.0)
    globals().update(model_context)
    save_object(make_postprocess_data(globals()), "data_for_post_process")

    start = timelib.time()
    for index, time_value in enumerate(time_list):
        if index == 0:
            previous_time = keep_training_flag[1] if keep_training_flag[0] else 0.0
        else:
            previous_time = time_list[index - 1]
        if time_value == previous_time and index > 0:
            previous_time = prev_time

        model.t = time_value
        trainer = PINNTrainer(
            physics,
            coordinate_input_data,
            scale_energy,
            keep_training_flag,
            training_cfg,
            adam_cfg,
        )
        train_time_step(
            trainer,
            time_value,
            previous_time,
        )
        keep_training_flag[0] = False

    print("Total time cost is", timelib.time() - start, "s")
