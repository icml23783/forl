from typing import List, Tuple, Callable
import libsumo as traci
import logging
import configparser

def get_vehicles_ahead_edge(vehicle_id):
    """
    Returns a list of vehicle IDs that are on the same edge (controlled by the next traffic light)
    and are closer to the traffic light than the ego vehicle.
    """
    # Get the next traffic light the vehicle will encounter.
    next_tls_info = traci.vehicle.getNextTLS(vehicle_id)
    if not next_tls_info:
        print("No upcoming traffic light for vehicle:", vehicle_id)
        return []
    
    # next_tls_info is a list of tuples. We take the first traffic light id.
    next_tls = next_tls_info[0][0]
    
    # Get the lanes controlled by this traffic light.
    lanes = traci.trafficlight.getControlledLanes(next_tls)
    if not lanes:
        print("No controlled lanes for traffic light:", next_tls)
        return []
    
    # Extract the edges from the lane ids (assuming lane id format 'edgeID_index').
    edges = [lane.split("_")[0] for lane in lanes]
    
    # Get the ego vehicle's route and filter to those edges.
    ego_route = traci.vehicle.getRoute(vehicle_id)
    ego_edges = [edge for edge in ego_route if edge in edges]
    if not ego_edges:
        print("Ego vehicle is not on any controlled edge.")
        return []
    
    # We'll use the first matching edge as the edge approaching the traffic light.
    tls_edge = ego_edges[0]
    
    # Retrieve the full list of vehicles in the simulation.
    vehicles = traci.vehicle.getIDList()
    
    # Compute the ego vehicle's distance to the traffic light.
    ego_lane = traci.vehicle.getLaneID(vehicle_id)
    ego_lane_length = traci.lane.getLength(ego_lane)
    ego_lane_position = traci.vehicle.getLanePosition(vehicle_id)
    ego_distance = ego_lane_length - ego_lane_position
    
    vehicles_ahead = []
    for veh in vehicles:
        # Check if the vehicle is on the same edge.
        veh_lane = traci.vehicle.getLaneID(veh)
        veh_edge = veh_lane.split("_")[0]
        if veh_edge != tls_edge:
            continue
        
        # Compute the vehicle's distance to the traffic light.
        lane_length = traci.lane.getLength(veh_lane)
        lane_position = traci.vehicle.getLanePosition(veh)
        veh_distance = lane_length - lane_position
        
        # If the vehicle is closer (less distance) to the traffic light than the ego vehicle, add it.
        if veh_distance < ego_distance:
            vehicles_ahead.append(veh)
    
    return vehicles_ahead


def get_preceding_vehicles(depth, id):
    """
    Determining preceding vehicles at the traffic light with depth ahead.
    Preceding vehicles are those that will arrive at the traffic light before the ego vehicle and in the
    same index as the ego vehicle.
    
    :param depth: Considering the traffic light at depth ahead (depth = 0 indicates next traffic light).
    :param id: ID of the ego vehicle whose preceding vehicles are determined.
    :return: Tuple of two dictionaries. The first dictionary contains the preceding vehicles with vehicle IDs as keys and their distances to the traffic light as values. The second dictionary contains the following vehicles with vehicle IDs as keys and their distances to the traffic light as values.
    """
    ego_tl_info = traci.vehicle.getNextTLS(id)
    if len(ego_tl_info) == 0:
        return {}, {}
    
    tl_distance_init = round(ego_tl_info[depth][2], 2)  # Corrected to get the distance value at the specified depth
    tl_index = ego_tl_info[depth][1]
    tl = ego_tl_info[depth][0]
    preceding_vehicles = {}
    following_vehicles = {}
    vehicleIDlist = traci.vehicle.getIDList()

    if vehicleIDlist:
        for vehicle in vehicleIDlist:
            if vehicle != id:
                try:
                    vehicle_tl_info = traci.vehicle.getNextTLS(vehicle)
                    if vehicle_tl_info:
                        tl_x_list = [tl_id[0] for tl_id in vehicle_tl_info]
                        if tl in tl_x_list:
                            depth_x = tl_x_list.index(tl)
                            tl_x_distance = vehicle_tl_info[depth_x][2]
                            tl_x_index = vehicle_tl_info[depth_x][1]
                            if tl_x_index == tl_index:
                                if tl_x_distance < tl_distance_init:
                                    preceding_vehicles[vehicle] = {'distance':tl_x_distance, 'speed': traci.vehicle.getSpeed(vehicle), 'acceleration': traci.vehicle.getAcceleration(vehicle)}  # Add the vehicle ID as the key and distance as the value
                                else:
                                    following_vehicles[vehicle] = {'distance':tl_x_distance, 'speed': traci.vehicle.getSpeed(vehicle), 'acceleration': traci.vehicle.getAcceleration(vehicle)}
                except traci.exceptions.TraCIException:
                    continue

    # Sorting the dictionary by distance values
    preceding_vehicles = dict(sorted(preceding_vehicles.items(), key=lambda item: item[1]['distance']))
    following_vehicles = dict(sorted(following_vehicles.items(), key=lambda item: item[1]['distance']))
    return preceding_vehicles, following_vehicles


def calculate_waitingDistance(tl_distance_init, up_phases_index, delay, id, depth):
    """
    Calculating waiting distance, in other words queue length, based on preceding vehicles at the traffic light
    with depth ahead
    :param tl_distance_init: Distance of the ego vehicle to the next traffic light
    :param up_phases_index: Next phases of the traffic light
    :param delay: Delay factor in order to compensate queue dissipation time
    :param depth: Considering the traffic light at depth ahead (depth = 0 indicates next traffic light)
    :return: Updated distance to the traffic light after subtracting the queue length (in meters)
    """

    state_list = []
    waiting_distance = 0

    precedingVehicles, _ = get_preceding_vehicles(depth, id)
    is_empty = all(not d for d in list(precedingVehicles))
    if is_empty:
        number_vehicles = 0
    else:
        new_precedingVehicles = list(precedingVehicles.keys())
        number_vehicles = len(new_precedingVehicles)
    #new_precedingVehicles = map(lambda y: y[1], precedingVehicles)
    #new_precedingVehicles = list(new_precedingVehicles)

    if number_vehicles > 0:

        for v in new_precedingVehicles:
            tl_distance_v = round(traci.vehicle.getNextTLS(v)[depth][2], 2)
            current_speed_v = round(traci.vehicle.getSpeed(v), 2)

            # Considering only those vehicles that will arrive at red or yellow phase
            if current_speed_v > 0.1:
                time_to_tl_v = round(tl_distance_v / current_speed_v)
                #if time_to_tl_v < 1000:
                reaching_state_v = up_phases_index[time_to_tl_v - 1]
                if reaching_state_v == "y":
                    state_list.append("r")
                else:
                    state_list.append(reaching_state_v)
                #else:
                #    pass
            else:
                state_list.append("r")

        if "r" in state_list:
            ind_state = state_list.index("r")
            waiting_distance = 1 + (number_vehicles - ind_state) * (
                        delay + traci.vehicle.getLength(id) + traci.vehicle.getMinGap(id))

    #if tl_distance_init > waiting_distance:
    tl_distance = round(tl_distance_init - waiting_distance, 2)
    #else:
    #    tl_distance = 0.1

    return tl_distance


def calculate_relevantSwitchTime(up_phases_index, time_to_tl, vehicle_id, depth):
    """
    Calculating relevant switch time from red to green or green to red, which will be used for calculating
    the speed advisory
    :param up_phases_index: Next phases of the traffic light
    :param time_to_tl: Time needed for the ego vehicle to reach the traffic light
    :param depth: Considering the traffic light at depth ahead (depth = 0 indicates next traffic light)
    :param id: ID of the vehicle for which the relevant switch time is determined
    :return: Current state of the traffic light, state at arrival of the ego vehicle, next switch of the
    ego vehicle (in seconds), relevant switch time for the ego vehicle (in seconds), duration of red phase (in seconds)
    """

    current_state = traci.vehicle.getNextTLS(vehicle_id)[depth][3].lower()
    if len(up_phases_index) < time_to_tl:
        return current_state, "unknown", -1, -1, -1

    reaching_state = up_phases_index[time_to_tl - 1]
    log.debug(f'TL: {traci.vehicle.getNextTLS(vehicle_id)[depth][0]}')

    # Identifying next switch time for ego link
    if current_state == "g":
        switch_state = "r"
    elif current_state == "r":
        switch_state = "g"

    if switch_state in up_phases_index:
        next_switch = up_phases_index.index(switch_state)
    else:
        next_switch = -1

    # Identifying relevant switchtime for next raffic light # TODO go back to red green yellow
    if reaching_state == "g":
        next_state = "r"
    elif reaching_state == "r":
        next_state = "g"

    new_list = up_phases_index[time_to_tl:]
    if next_state in new_list:
        index = new_list.index(next_state)
        relevant_switchtime = index + time_to_tl + 1
    else:
        relevant_switchtime = "unknown"
        return current_state, reaching_state, next_switch, relevant_switchtime, -1

    # Identifying Red Phase Duration
    red_list = up_phases_index[next_switch:]
    ind_r1 = red_list.index("r")
    red_list_2 = red_list[ind_r1:]
    if "g" in red_list_2:
        ind_r2 = red_list_2.index("g")
        red_list_3 = red_list_2[:ind_r2]
        red_duration = len(red_list_3)
    else:
        red_duration = len(red_list_2)

    return current_state, reaching_state, next_switch, relevant_switchtime, red_duration

def get_tl_info_from_tlid(tl_id: str, index: int, up_duration:int) -> Tuple[List[str], List[str], int]:
    """
    Get the traffic light information of the next traffic light and specifically the index the ego vehicle is approaching
    :param tl_id: id of the traffic light
    :param index: index of the traffic light where the phase should be returned
    :return: list of the phases of the tlid and the index
    """
    logic = traci.trafficlight.getAllProgramLogics(tl_id)
    program = traci.trafficlight.getProgram(tl_id)
    for l in logic:
        if l.programID == program:
            current_logic = l
            break
    next_switch = traci.trafficlight.getNextSwitch(tl_id) - traci.simulation.getTime()
    current_phase = traci.trafficlight.getPhase(tl_id)
    num_phases = len(current_logic.phases)
    
    def get_upcoming_phases(duration, current_phase, start_switch):
        phases = []
        time_left = start_switch
        phase_idx = current_phase

        while duration > 0:
            phase_duration = current_logic.phases[phase_idx].minDur
            while time_left > 0 and duration > 0:
                phases.append(current_logic.phases[phase_idx].state)
                time_left -= 1
                duration -= 1

            phase_idx = (phase_idx + 1) % num_phases
            time_left = current_logic.phases[phase_idx].minDur

        return [phase[index] for phase in phases]

    upcoming_phases = get_upcoming_phases(up_duration, current_phase, next_switch)
    return upcoming_phases

def get_tl_info(id, up_duration=1500, prev_duration=100, next=0) -> Tuple[List[str], List[str], int]:
    """
    Get the traffic light information of the next traffic light and specifically the index the ego vehicle is approaching
    :param id: id of the ego vehicle
    :param up_duration: number of steps to look ahead
    :param prev_duration: number of steps to look back
    :param next: index of the traffic light link the ego vehicle is approaching
    :return: list of the phases the ego vehicle is approaching, list of the phases the ego vehicle is leaving,
    index of the traffic light the ego vehicle is approaching
    """
    next_tls = traci.vehicle.getNextTLS(id)[next]
    tl = next_tls[0]
    tl_index = next_tls[1]
    logic = traci.trafficlight.getAllProgramLogics(tl)
    program = traci.trafficlight.getProgram(tl)
    for l in logic:
        if l.programID == program:
            current_logic = l
            break

    next_switch = traci.trafficlight.getNextSwitch(tl) - traci.simulation.getTime()
    current_phase = traci.trafficlight.getPhase(tl)
    num_phases = len(current_logic.phases)

    def get_upcoming_phases(duration, current_phase, start_switch):
        phases = []
        time_left = start_switch
        phase_idx = current_phase

        while duration > 0:
            phase_duration = current_logic.phases[phase_idx].minDur
            while time_left > 0 and duration > 0:
                phases.append(current_logic.phases[phase_idx].state)
                time_left -= 1
                duration -= 1

            phase_idx = (phase_idx + 1) % num_phases
            time_left = current_logic.phases[phase_idx].minDur

        return [phase[tl_index] for phase in phases]

    def get_previous_phases(duration, current_phase, start_switch):
        phases = []
        time_passed = current_logic.phases[current_phase].minDur - start_switch
        phase_idx = current_phase

        while duration > 0:
            phase_duration = current_logic.phases[phase_idx].minDur
            while time_passed > 0 and duration > 0:
                phases.append(current_logic.phases[phase_idx].state)
                time_passed -= 1
                duration -= 1

            phase_idx = (phase_idx - 1) % num_phases
            time_passed = current_logic.phases[phase_idx].minDur

        return [phase[tl_index] for phase in phases]

    up_phases_index = get_upcoming_phases(up_duration, current_phase, next_switch)
    pre_phases_index = get_previous_phases(prev_duration, current_phase, next_switch)

    return up_phases_index, pre_phases_index, tl_index

def get_distance(vehicle_id: str, next_tls_id: str, next_tls_index: int) -> float:
    tl_distance = round(traci.vehicle.getNextTLS(vehicle_id)[next_tls_id][next_tls_index][2], 2)
    return tl_distance

def get_phase_on_arrival(
    vehicle_id: str,
    next_tls_id: str, 
    next_tls_index: int,
    current_time: int,
    tl_info_manager,
    max_speed: float,
    speed: str = 'current'
) -> int:
    """
    Calculate whether a vehicle will arrive at a traffic light during a green or red phase.

    Args:
        vehicle_id: ID of the vehicle
        next_tls_id: ID of the next traffic light
        next_tls_index: Index of the relevant signal in the traffic light
        current_time: Current simulation time
        tl_info_manager: Manager containing traffic light phase information
        max_speed: Maximum allowed speed
        speed: Which speed to use for calculation - 'current' or 'max'

    Returns:
        1 if vehicle arrives during green phase, 0 if red phase, -1 if calculation fails
    """
    assert speed in ['current', 'max']
    current_time = int(traci.simulation.getTime())
    tl_phases = tl_info_manager.all_tl_phases[next_tls_id]
    try:
        tl_phases[current_time + 200] is not None
    except:
        logging.info(f"no tl phases for {next_tls_id} at time {current_time + 200}")
        return -1
    assert tl_phases[current_time + 200] is not None
    up_phases_index = [tl_phases[key][next_tls_index].lower() for key in range(current_time, current_time + 200)]
    
    current_speed = round(traci.vehicle.getSpeed(vehicle_id), 2)
    tl_distance = get_distance(vehicle_id, next_tls_index)
    
    if speed == 'max':
        time_to_tl = min(round(tl_distance/(max_speed + 1e-6)), 199)
    else:
        if current_speed < 0.1:
            return -1
        time_to_tl = min(round(tl_distance/(current_speed + 1e-6)), 199)
    if len(up_phases_index) < time_to_tl:
        time_to_tl = len(up_phases_index) - 1
    phase_on_arrival = up_phases_index[time_to_tl]
    
    if phase_on_arrival == "g":
        return 1
    else:
        return 0

def get_current_phase(vehicle_id: str, depth: int, tl_info_manager) -> int:
    next_tls = traci.vehicle.getNextTLS(vehicle_id)
    if len(next_tls) - 1 < depth:
        return -1
    tls_id = next_tls[depth][0]
    tl_phase = tl_info_manager.all_tl_phases[tls_id][traci.simulation.getTime()]
    tl_phase_binarized = 1 if tl_phase.lower() == 'g' else 0
    return tl_phase_binarized

def get_next_green_red_switch(
    tl_info_manager: Callable,
    base_time: int,
    num_switches: int, 
    next_tls_id: str,
    next_tls_index: int,
) -> List[int]:
    """Get the next N phase switches for a traffic light relative to a base time.

    Args:
        tl_info_manager: Manager containing traffic light phase information
        base_time: Reference time to calculate switches from. Can be:
            - Current simulation time ('current')
            - Arrival time at current speed ('current_speed') 
            - Arrival time at max speed ('max_speed')
        num_switches: Number of phase switches to return
        next_tls_id: ID of the traffic light to check
        next_tls_index: Index of the relevant signal in the traffic light

    Returns:
        List of integers representing timesteps until each phase switch,
        relative to base_time. Returns -1 for any switches that cannot be found.
    """
    switches = []

    tl_phases = tl_info_manager.all_tl_phases[next_tls_id]
    current_phase = tl_phases[base_time][next_tls_index]
    max_time = max(tl_phases.keys())

    def find_next_switch(current_phase: str, start_time: int) -> int:
        """Find next time when traffic light phase changes.
        
        Args:
            current_phase: Current traffic light phase
            start_time: Time to start searching from
            
        Returns:
            Timestep of next phase switch, or -1 if none found
        """
        for timestep in range(int(start_time), int(max_time)):
            if tl_phases[timestep][next_tls_index] != current_phase:
                return timestep
        return -1

    current_time = base_time
    for _ in range(num_switches):
        next_switch = find_next_switch(current_phase, current_time)
        if next_switch == -1:
            # Fill remaining slots with -1 if no more switches found
            switches.extend([-1] * (num_switches - len(switches)))
            break
            
        switches.append(next_switch - base_time)
        current_phase = tl_phases[next_switch][next_tls_index]
        current_time = next_switch

    return switches

def get_blocking_cars(vehicle_id: str, tl_index: int) -> int:
    next_tls = traci.vehicle.getNextTLS(vehicle_id)[0][0]
    return traci.trafficlight.getBlockingVehicles(next_tls, tl_index)

def get_phases_index(vehicle_id: str) -> Tuple[List[str], List[str]]:
    try:
        up_phases_index, pre_phases_index, tl_index = get_tl_info(vehicle_id)
        return up_phases_index, pre_phases_index
    except:
        return 0, 0

if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)