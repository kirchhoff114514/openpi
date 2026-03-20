import dataclasses
import logging
import time

import numpy as np
from openpi_client import action_chunk_broker
from openpi_client import websocket_client_policy as _websocket_client_policy
import tyro

import robot_utils


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    prompt: str = "pick up the toy"
    hz: float = 10.0
    action_horizon: int = 50


def main(args: Args) -> None:
    ws_client_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
    )
    logging.info("Server metadata: %s", ws_client_policy.get_server_metadata())
    policy = action_chunk_broker.ActionChunkBroker(
        policy=ws_client_policy,
        action_horizon=args.action_horizon,
    )

    robot = robot_utils.XRobot(prompt=args.prompt)
    period_s = 1.0 / args.hz

    while True:
        loop_start = time.time()

        logging.info("getting observation")
        observation = robot.get_observation()

        logging.info("running inference")
        inference = policy.infer(observation)
        action = np.asarray(inference["actions"], dtype=np.float32)

        logging.info("executing action")
        robot.execute_action(action)

        elapsed = time.time() - loop_start
        sleep_s = period_s - elapsed
        if sleep_s > 0:
            time.sleep(sleep_s)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)

