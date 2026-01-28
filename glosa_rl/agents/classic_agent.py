import libsumo as traci
import numpy as np
import configparser
import logging
import gymnasium as gym
from glosa_rl.GLOSA_gym.action import map_values
from typing import Dict
from glosa_rl.GLOSA_gym.state_extractors import get_tl_info, calculate_relevantSwitchTime, calculate_waitingDistance

logging.basicConfig(level=logging.INFO)
log=logging.getLogger(__name__)

"""
For the calulation keep in mind that the phase output is converted into 0 = r and 1 = g
"""

class ClassicAgent:
    def __init__(self, config: configparser.ConfigParser):
        # Classic configs
        self.algo_queue = config.get('classic', 'algo_queue')
        self.algo_multi = config.get('classic', 'algo_multi')
        self.delay = config.getfloat('classic', 'delay')
        self.len_up_phases = config.getint('Simulation', 'len_up_phases')

        # GLOSA general
        self.max_speed = config.getfloat('GLOSA_general', 'max_speed')
        self.min_speed = config.getfloat('GLOSA_general', 'min_speed')
        self.steps = config.getint('GLOSA_general', 'steps')
        self.action_type = config.get('GLOSA_general', 'action_type')
        self.max_acceleration = config.getfloat('GLOSA_general', 'max_acceleration')
        # Depth is reduced by one to index properly
        self.depth = config.getint('GLOSA_general', 'depth') - 1

        # Activation time
        self.activation_time = 20

        # Define the observation space
        self.observation_space = dict({
            'id': str
        })
    
    def set_tl_tracker(self, tl_tracker):
        self.tl_tracker = tl_tracker

    def predict(self, observation: gym.spaces.Dict, **kwargs):
        """
        Generate speed or acceleration advisory based on the current observation.
        Returns the mapped action and None for compatibility.
        """
        if isinstance(observation['id'], list):
            result, info = self.batch_predict(observation)
            return result, info
        else:
            result, info = self._predict_single(observation)
            return result, info
    
    def batch_predict(self, observation: gym.spaces.Dict):
        full_results = []
        full_info = []
        for i, id in enumerate(observation['id']):
            result, info = self._predict_single({k: v[i] for k, v in observation.items()})
            full_results.append(result)
            full_info.append(info)
        return full_results, full_info

    
    def _predict_single(self, observation: gym.spaces.Dict):
        vehicle_id = observation.get('id')

        # get the index the vehicle is approaching
        next_tls = traci.vehicle.getNextTLS(vehicle_id)
        if len(next_tls) == 0:
            return self._to_action(self.max_speed), ['nan']
        else:
            tl_index = next_tls[0][1]

        # Early exit: no vehicle or no traffic light ahead
        next_tls = traci.vehicle.getNextTLS(vehicle_id)
        if vehicle_id not in traci.vehicle.getIDList() or not next_tls:

            return self._to_action(self.max_speed), ['nan']

        # Get upcoming phases and exit if no red/green cycle
        up_phases = self.tl_tracker.phases[tl_index]

        # limit the phases to the tracking horizon
        up_phases = up_phases[:self.len_up_phases]

        # up_phases = [p.lower() for p in up_phases]
        tl_dist = self._get_effective_distance(vehicle_id, up_phases)
        current_speed = round(traci.vehicle.getSpeed(vehicle_id), 2)

        if tl_dist > 0 and current_speed >= 0.1:
            speed_adv = self._compute_speed_advisory(
                vehicle_id, up_phases, current_speed, tl_dist
            )
            """
            acc_adv = calculate_accelerationAdvisory( # TODO
                up_phases, tl_dist, self.max_speed, self.max_acceleration,
                current_speed, vehicle_id, speed_adv
            )
            """
        else:
            speed_adv = self.max_speed
            """
            acc_adv = self.max_acceleration
            """

        # Double the acceleration recommendation
        """
        acc_adv *= 2
        """
        # print(f"Final advisories - speed: {speed_adv} for vehicle {vehicle_id} with distance {tl_dist} and speed {current_speed}")

        return self._to_action(speed_adv), up_phases

    def _get_effective_distance(self, vid: str, phases: list) -> float:
        raw = round(traci.vehicle.getNextTLS(vid)[0][2], 2)
        if self.algo_queue.upper() == "WAITING":
            return calculate_waitingDistance(raw, phases, self.delay, vid, depth=0)
        return raw

    def _compute_speed_advisory(
        self, vid: str, phases: list, current_speed: float, current_distance: float
    ) -> float:
        # Estimate arrival time one step later to avoid zero-division edge
        """_, reach_state, _, switch_time, red_dur = calculate_relevantSwitchTime(
            phases, arrival, vid, depth=0
        )
        """
        base = calculate_speedAdvisory(
            phases, current_speed, current_distance, self.max_speed, self.min_speed, self.max_acceleration, self.activation_time
        )
        return base

    def _to_action(self, value: float, is_acc: bool = False) -> float:
        orig_min, orig_max = (
            (self.min_acceleration, self.max_acceleration)
            if is_acc else (self.min_speed, self.max_speed)
        )
        return map_values(
            original_value=value,
            new_min=-1, new_max=1,
            original_min=orig_min, original_max=orig_max
        )


def calculate_speedAdvisory(up_phases_index, current_speed, current_distance,
                            max_speed, min_speed, max_acceleration, activation_time):
    """
    Calculate the speed advisory for the ego vehicle based on traffic light phases and vehicle state.

    Args:
        up_phases_index (list[int]): Future traffic light phases (0=red, 1=green) at each second ahead
        current_speed (float): Current speed of the ego vehicle [m/s]
        current_distance (float): Distance of the ego vehicle to the traffic light [m]
        max_speed (float): Maximum allowed speed [m/s]
        min_speed (float): Minimum allowed speed [m/s]
        max_acceleration (float): Maximum acceleration [m/s^2]
        activation_time (float): Activation horizon [s]

    Returns:
        float: Speed advisory for the ego vehicle
    """

    if current_speed < 0.1:
        return max_speed

    time_to_tl = int(current_distance / current_speed) - 1

    if time_to_tl >= len(up_phases_index) or time_to_tl < 0:
        return max_speed

    if time_to_tl > activation_time:
        return max_speed

    # -------------------------
    # Case 1: arrival would be red
    # -------------------------
    if up_phases_index[time_to_tl] == 0:
        # Option 1: accelerate to reach an earlier green
        earlier_green_indexes = [i for i in range(time_to_tl) if up_phases_index[i] == 1]
        possible_speeds = []
        for i in earlier_green_indexes:
            # Required average speed to reach TL exactly at second i
            required_speed = current_distance / (i + 1)
            # Max speed reachable under acceleration constraint
            reachable_speed = min(max_speed, current_speed + max_acceleration * (i + 1))
            if min_speed <= required_speed <= reachable_speed:
                possible_speeds.append(required_speed)

        if possible_speeds:
            return max(possible_speeds)  # take the fastest feasible option

        # Option 2: decelerate to catch the next green
        new_list = up_phases_index[time_to_tl:]
        if 1 in new_list:
            next_green_index = new_list.index(1) + time_to_tl
        else:
            next_green_index = len(up_phases_index)
        speed_advisory = current_distance / next_green_index
        return max(min(speed_advisory, max_speed), min_speed)

    # -------------------------
    # Case 2: arrival would be green
    # -------------------------
    elif up_phases_index[time_to_tl] == 1:
        # Option 1: check if it's possible to arrive earlier at a green
        earlier_green_indexes = [i for i in range(time_to_tl) if up_phases_index[i] == 1]
        possible_speeds = []
        for i in earlier_green_indexes:
            required_speed = current_distance / (i + 1)
            reachable_speed = min(max_speed, current_speed + max_acceleration * (i + 1))
            if min_speed <= required_speed <= reachable_speed:
                possible_speeds.append(required_speed)

        if possible_speeds:
            return max(possible_speeds)

        # If not, just keep current speed (or max speed as fallback)
        return min(current_speed, max_speed)

    return max_speed

    #     # Optionally extend to multiple traffic lights
    #     if base > self.min_speed and self.algo_multi == "MULTI" and self.depth > 0:
    #         return self._apply_multi_gloSA(vid, current)
    #     return base

    # def _apply_multi_gloSA(self, vid: str, current: float) -> float:
    #     tls = traci.vehicle.getNextTLS(vid)
    #     max_depth = min(self.depth, len(tls) - 1)
    #     for n in range(max_depth, -1, -1):
    #         adv, states = multiGLOSA(
    #             n, self.delay, current,
    #             self.max_speed, self.min_speed,
    #             self.algo_queue, self.algo_multi, vid
    #         )
    #         if 'r' not in states:
    #             return adv
    #     return self.min_speed
"""
def multiGLOSA(depth, delay, current_speed, max_speed, min_speed, algo_queue, algo_multi, id):

    multistate_list_d = []

    up_phases_index_d, _, _ = get_tl_info(id, up_duration=5000, prev_duration=0, next=depth)
    up_phases_index_d = [x.lower() for x in up_phases_index_d]
    up_phases_index_d = up_phases_index_d[0:]


    #print("Up_phases_index_d:", up_phases_index_d)

    tl_distance_init_d = round(traci.vehicle.getNextTLS(id)[depth][2], 2)

    if algo_queue == "BASIC":
        tl_distance_d = tl_distance_init_d

    elif algo_queue == "WAITING":
        tl_distance_d = calculate_waitingDistance(tl_distance_init_d, up_phases_index_d, delay, id, depth)

    #print("old tl_distance_d:", tl_distance_init_d)
    #print("new tl_distance_d:", tl_distance_d)

    time_to_tl_d = int(tl_distance_d / current_speed)

    current_state_d, reaching_state_d, next_switch_d, relevant_switchtime_d, red_duration_d = calculate_relevantSwitchTime(up_phases_index_d, time_to_tl_d, id, depth)

    advisory_speed_d = calculate_speedAdvisory(up_phases_index_d, reaching_state_d, current_speed, tl_distance_d, relevant_switchtime_d, red_duration_d, max_speed, min_speed) #TODO algo_multi

    #print("current_state_d", current_state_d)
    #print("reaching_state_d :", reaching_state_d)
    #print("next_switch_d:", next_switch_d)
    #print("TTL_d:", time_to_tl_d)
    #print("Relevant switchtime_d:", relevant_switchtime_d)
    #print("Advisory_speed_d:", advisory_speed_d)

    for m in reversed(range(0, depth)):

        globals()["up_phases_index_" + str(m)], _, _ = get_tl_info(id, up_duration=5000, prev_duration=0, next=m)
        globals()["up_phases_index_" + str(m)] = [x.lower() for x in globals()["up_phases_index_" + str(m)]]
        globals()["up_phases_index_" + str(m)] = globals()["up_phases_index_" + str(m)][0:]
        #globals()["tl_distance_init" + str(m)] = round(traci.vehicle.getNextTLS(id)[m][2], 2)
        #print("m:", m)
        #print(globals()["up_phases_index_" + str(m)])
        #if algo_Queue == "BASIC":
        #    globals()["tl_distance_" + str(m)] = globals()["tl_distance_init" + str(m)]
#
        #elif algo_Queue == "WAITING":
        #    globals()["tl_distance_" + str(m)] = calculate_waitingDistance(globals()["tl_distance_init" + str(m)], globals()["up_phases_index_"+str(m)], delay, m)

        globals()["tl_distance_" + str(m)] = round(traci.vehicle.getNextTLS(id)[m][2], 2)


        globals()["time_to_tl_" + str(m)] = int(globals()["tl_distance_" + str(m)] / advisory_speed_d)
        globals()["reaching_state_" + str(m)] = globals()["up_phases_index_" + str(m)][globals()["time_to_tl_" + str(m)] - 1]

        multistate_list_d += (str(globals()["reaching_state_" + str(m)]))

    #print("multistate_list_d:", multistate_list_d)

    return advisory_speed_d, multistate_list_d

def calculate_accelerationAdvisory(up_phases_index, tl_distance, max_speed, max_acceleration, current_speed, vehicle_id, speed_advisory):

    #TODO MA Classic GLOSA

    min_time_to_tl = int(tl_distance / max_speed)
    current_state, reaching_state, next_switch, relevant_switchtime, red_duration = calculate_relevantSwitchTime(
        up_phases_index, min_time_to_tl, vehicle_id, depth=0)

    if min_time_to_tl != 0:
        if reaching_state == 'g':
            time_to_arrive = min_time_to_tl
        else:
            time_to_arrive = relevant_switchtime

        #Acc V1
        #if current_speed > speed_advisory:
        #    advisory_acc = -max_acceleration
        #elif current_speed < speed_advisory:
        #    advisory_acc = max_acceleration
        #else:
        #    advisory_acc = 0

        #Acc V2, unabhängig von speed_advisory
        #if current_speed < 6.94:
        #    advisory_acc = max_acceleration
        #else:
        advisory_acc = (2*(tl_distance - current_speed * time_to_arrive)) / time_to_arrive**2

        #Acc V3
        #advisory_acc = (speed_advisory - current_speed) / 1

    else:
        advisory_acc = max_acceleration

    return advisory_acc
"""

"""
    def ma_predict(self, vehicle_id):
        # log.debug(f"Observation: {obs}")
        # if obs[0] == 0:
        #    return self.max_speed, None
        # else:

        try:
            up_phases_index, pre_phases_index, tl_index = get_tl_info(vehicle_id, up_duration=1000, prev_duration=100,
                                                                  next=0)

            up_phases_index = [x.lower() for x in up_phases_index]
            speed_advisory = self.max_speed
            acc_advisory = self.max_acceleration

            if vehicle_id in traci.vehicle.getIDList():
                tl_distance_init = round(traci.vehicle.getNextTLS(vehicle_id)[0][2],
                                         2)  # Distance of the ego vehicle to the traffic light

                # **************************************************
                # Distinguishing between algorithms "basic" and "waiting"
                if (self.algo_queue == "WAITING"): # & (self.algo_multi == "SINGLE"):
                    tl_distance = calculate_waitingDistance(tl_distance_init, up_phases_index, self.delay, vehicle_id,
                                                            depth=0)
                else:
                    tl_distance = tl_distance_init

                #log.debug(f"Distance to traffic light: {tl_distance}")

                # **************************************************
                # Identifying arrival time of the ego vehicle based on its current speed
                current_speed = round(traci.vehicle.getSpeed(vehicle_id), 2)
                #log.debug(f"Current speed: {current_speed}")

                if tl_distance <= 0:
                    speed_advisory = self.max_speed
                    acc_advisory = self.max_acceleration
                elif (tl_distance > 0) & (current_speed >= 0.1):
                    time_to_tl = round(tl_distance / current_speed)
                    #log.debug(f"Time to traffic light: {time_to_tl}")

                    # Identifying switch time, arrival time and reaching state
                    current_state, reaching_state, next_switch, relevant_switchtime, red_duration = calculate_relevantSwitchTime(
                        up_phases_index, time_to_tl, vehicle_id, depth=0)

                    if time_to_tl == next_switch:
                        time_to_tl += 1

                    if (tl_distance <= self.activation_distance) & (time_to_tl <= 1000) & (
                            time_to_tl > 0):  # Speed advisory at specific activation distance
                        #log.debug(f"Current State: {current_state}, Reaching State: {reaching_state}")

                        # **************************************************
                        # Calculating speed advisory
                        advisory_speed = calculate_speedAdvisory(up_phases_index, reaching_state, current_speed,
                                                                 tl_distance, relevant_switchtime, red_duration,
                                                                 self.max_speed, self.min_speed)


                        # **************************************************
                        # Multi-GLOSA
                        if (advisory_speed > self.min_speed) & (self.algo_multi == "MULTI") & (self.depth != 0):
                            len_nextTLS = len(traci.vehicle.getNextTLS(vehicle_id))
                            try:
                                if len_nextTLS > self.depth:
                                    self.depth = self.depth
                                else:
                                    self.depth = len_nextTLS - 1

                                for n in reversed(range(0, self.depth + 1)):
                                    globals()["advisory_speed_" + str(n)], globals()[
                                        "multistate_list_" + str(n)] = multiGLOSA(n, self.delay, current_speed,
                                                                                  self.max_speed, self.min_speed,
                                                                                  self.algo_queue,
                                                                                  self.algo_multi, vehicle_id)

                                    if 0 in globals()["multistate_list_" + str(
                                            n)]:  # or "y" in globals()["multistate_list_" + str(n)]:
                                        pass  # TODO
                                    else:
                                        speed_advisory = globals()["advisory_speed_" + str(n)]
                                        break
                            except:
                                speed_advisory = advisory_speed
                        else:
                            speed_advisory = advisory_speed

                    # **************************************************
                    # Calculating acceleration advisory
                    acc_advisory = calculate_accelerationAdvisory(up_phases_index, tl_distance, self.max_speed,
                                                                  self.max_acceleration, current_speed, vehicle_id,
                                                                  speed_advisory)

                else:
                    speed_advisory = self.max_speed
                    acc_advisory = self.max_acceleration
        except:
            speed_advisory = self.max_speed
            acc_advisory = self.max_acceleration


        #log.debug(f"Speed advisory final: {speed_advisory}")
        acc_advisory = 2 * acc_advisory

        if self.action_type == 'speed':
            return speed_advisory, None
        elif self.action_type == "acceleration":
            return acc_advisory, None
"""