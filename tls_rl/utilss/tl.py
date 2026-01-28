import libsumo as traci
import logging
from typing import List, Tuple
import os
from xml.etree import ElementTree as ET

def get_tl_infos(sumo_path: str, tls_id: str) -> Tuple[int, int]:
    """
    This function retrieves information from a SUMO network file for a specific traffic light.
    Args:
        sumo_path (str): Directory path containing the SUMO network file (.net.xml).
        tls_id (str): The ID of the traffic light to inspect.
    Returns:
        (int, int):
            The total number of phases for the specified traffic light 
            and the number of state indexes in each phase.
    """
    # extract the net file from teh sumo path (end with .net.xml)
    net_file = [f for f in os.listdir(sumo_path) if f.endswith('.net.xml')]
    assert len(net_file) == 1, f'Found {len(net_file)} net files in {sumo_path}'
    net_file = net_file[0]

    # read the net file which is a .xml
    net = ET.parse(os.path.join(sumo_path, net_file)).getroot()
    matching_logic = None
    for logic in net.findall('tlLogic'):
        if logic.get('id') == tls_id:
            matching_logic = logic
            break
    if matching_logic is None:
        raise ValueError(f"Traffic light with id {tls_id} not found")

    phases = []
    for phase in matching_logic.findall('phase'):
        phases.append({
            'duration': phase.get('duration'),
            'state': phase.get('state')
        })
    
    assert len(phases) > 0, f"Traffic light {tls_id} has no phases"
    # TODO: INsert proper yellow and red phases back into the simulation
    # assert len(phases) % 3 == 0, f"Traffic light {tls_id} has an invalid number of phases"

    #num_phases = len(phases) / 3 # green, yellow, red phases per index
    # TODO check for more things in the phase definition

    num_phases = len(phases)

    num_indexes = len(phases[0].get('state'))

    return int(num_phases), int(num_indexes)

if __name__ == '__main__':
    raise NotImplementedError("This script is not meant to be run directly")
