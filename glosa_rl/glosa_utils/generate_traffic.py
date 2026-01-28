import yaml
import os
import random
import xml.etree.ElementTree as ET


def load_yaml(file_path):
    """
    Loads a YAML file and returns its content as a dictionary.
    :param file_path: Path to the YAML file
    :return: Dictionary containing YAML content
    """
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

def extract_simulation_configs(file_path, scenario):
    """
    Extracts the ego routes from the given YAML file based on the scenario name.
    :param file_path: Path to the YAML file
    :param scenario: Scenario name to look up in the YAML file
    :return: List of ego routes
    """
    config = load_yaml(file_path)
    routes = config.get(scenario, {}).get('ego_routes', [])
    start_time = config.get(scenario, {}).get('simulation_min_starttime', [])
    return [route.strip() for route in routes] , start_time

def generate_traffic_xml(start_time, routes, num_vehicles, file_name: str, sumo_path: str):
    """
    Generates an XML file defining random traffic based on the given ego route.
    :param start_time: Start time of the simulation
    :param routes: List of ego routes
    :param num_vehicles: Number of vehicles to be generated
    :param file_name: Name of the output XML file
    :param sumo_path: Path to the SUMO folder where the XML file will be stored
    """
    root = ET.Element("routes")
    ET.SubElement(root, 'vType', id='standard_car')

    vehicles = []
    end_time = start_time + 3600
    for i in range(num_vehicles):
        departure_time = random.randint(start_time, end_time)

        vehicle = ET.Element("vehicle", id=str(i), type="standard_car", depart=str(departure_time), departLane='free', departSpeed='max')
        route = ET.Element("route", edges=str(routes[0]))
        vehicle.append(route)

        vehicles.append((departure_time, vehicle))

    vehicles.sort(key=lambda x: x[0])

    for _, vehicle_element in vehicles:
        root.append(vehicle_element)

    file_path = os.path.join(sumo_path, file_name)
    tree = ET.ElementTree(root)
    tree.write(file_path, encoding="utf-8", xml_declaration=True)

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    content = content.replace('<routes', '\n<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd"')
    content = content.replace('<vType', '\n    <vType')
    content = content.replace('<vehicle', '\n    <vehicle')
    content = content.replace('<route', '\n        <route')
    content = content.replace(' /></vehicle>', '/>\n    </vehicle>')

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(content)

if __name__ == "__main__":
    # Configuration settings
    # Extract scenario and number of vehicles from the scenario string
    scenario = "multiTL_doubleLane_500"
    scenario_parts = scenario.rsplit("_", 1)
    num_vehicles = int(scenario_parts[1]) if len(scenario_parts) > 1 and scenario_parts[1].isdigit() else 0

    yaml_file = "../configs/simulation_configurations.yaml"  # Path to the YAML file
    routes, start_time = extract_simulation_configs(yaml_file, scenario)
    file_name = f"{scenario}_randomtraffic.rou.xml"
    sumo_path = "../sumo_sim"  # Path for SUMO files

    print("Extracted routes:", routes)
    print("Generated file name:", file_name)

    if routes:
        generate_traffic_xml(start_time, routes, num_vehicles, file_name, sumo_path)