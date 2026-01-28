import xml.etree.ElementTree as ET
import random
import argparse

def generate_routes(veh_per_hour, simulation_time=5000, output_file="random_routes.rou.xml"):
    """
    Generates a SUMO route file with vehicles departing randomly between 0 and simulation_time.
    
    Args:
        veh_per_hour (float): Arrival rate in vehicles per hour.
        simulation_time (int): Total simulation time in seconds.
        output_file (str): Name of the output route file.
    """
    # Calculate number of vehicles: rate (veh/hour) * simulation duration (sec) / 3600 (sec/hour)
    num_vehicles = int(veh_per_hour * simulation_time / 3600)
    
    # Create the root element for the route file.
    routes = ET.Element("routes")
    
    # Define a vehicle type (vType). Adjust parameters as needed.
    ET.SubElement(routes, "vType", id="car",
                  accel="2.6", decel="4.5", length="5", minGap="2.5",
                  maxSpeed="70", sigma="0.5")
    
    # Define a route. Here, "E5 E7" is chosen as an example route (from south entrance to north exit).
    ROUTES = {
    "south_right":   "E5 E6",
    "south_straight":"E5 E7",
    "south_left":    "E5 E8",
    "east_right":    "-E6 E7",
    "east_straight": "-E6 E8",
    "east_left":     "-E6 -E5",
    "north_right":   "-E7 E8",
    "north_straight":"-E7 -E5",
    "north_left":    "-E7 E6",
    "west_right":    "-E8 -E5",
    "west_straight": "-E8 E6",
    "west_left":     "-E8 E7",
    }
    for key, route in ROUTES.items():
        ET.SubElement(routes, "route", id=f"{key}", edges=route)

    
    # Generate each vehicle with a random departure time.
    depart_times = sorted(random.uniform(0, simulation_time) for _ in range(num_vehicles))

    for i, depart in enumerate(depart_times):
        # randomly assign a route to the vehicle
        route = random.choice(list(ROUTES.keys()))

        ET.SubElement(routes, "vehicle", id=f"veh_{i}", type="car", 
                      route=route, depart=f'{depart:.2f}')
    
    # Write the XML tree to a file with proper XML declaration.
    tree = ET.ElementTree(routes)
    tree.write(output_file, encoding="UTF-8", xml_declaration=True)
    print(f"Generated {num_vehicles} vehicles in route file '{output_file}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate random SUMO traffic routes")
    parser.add_argument("--veh_per_hour", type=float, default=600,
                        help="Arrival rate in vehicles per hour (default: 600)")
    parser.add_argument("--simulation_time", type=int, default=5000,
                        help="Simulation time in seconds (default: 5000)")
    parser.add_argument("--output", type=str, default="random_routes.rou.xml",
                        help="Output route file name (default: random_routes.rou.xml)")
    
    args = parser.parse_args()
    generate_routes(args.veh_per_hour, args.simulation_time, args.output)
