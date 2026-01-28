import random
import libsumo as traci

class V2XTracker:
    def __init__(self):
        """
        Initializes the V2X class with a given penetration rate.
        """

        self.v2x_vehicles = set()
        self.non_v2x_vehicles = set()

    def update(self):
        """
        Updates the V2X and non-V2X vehicle lists based on the current simulation state.
        """
        # Get the list of all vehicles currently in the simulation
        all_vehicles = set(traci.vehicle.getIDList())

        # Remove vehicles that are no longer in the simulation
        self.v2x_vehicles.intersection_update(all_vehicles)
        self.non_v2x_vehicles.intersection_update(all_vehicles)

        # Identify new vehicles and classify them
        new_vehicles = all_vehicles - self.v2x_vehicles - self.non_v2x_vehicles
        for vehicle in new_vehicles:
            if random.random() < self.penetration_rate:
                self.v2x_vehicles.add(vehicle)
            else:
                self.non_v2x_vehicles.add(vehicle)
    
    def set_penetration_rate(self, v2x_rate: float):
        assert 0 <= v2x_rate <= 1, "Penetration rate must be between 0 and 1."
        self.penetration_rate = v2x_rate
    
    def reset(self, penetration_rate: float):
        self.v2x_vehicles = set()
        self.non_v2x_vehicles = set()
        self.set_penetration_rate(penetration_rate)

class VehicleTLTracker:
    """
    Class that tracks the vehicles that appeared in the simulation and the 
    TL as target.
    """
    def __init__(self):
        self.vehicles = set()

    def update(self, current_vehicles: list):
        self.vehicles.update(current_vehicles)
    
    def reset(self):
        self.vehicles = set()

class VehicleWaitingTracker:
    """
    Class that tracks how long vehicles already waited at the controlled TL.
    """

    def __init__(self):
        self.waiting_times = {}
    
    def update(self, current_vehicles: list):
        current_vehicles_set = set(current_vehicles)
        for vehicle in current_vehicles_set:
            self.waiting_times[vehicle] = self.waiting_times.get(vehicle, 0) + 1
        
        # Remove vehicles that are no longer in the current vehicles list
        self.waiting_times = {vehicle: time for vehicle, time in self.waiting_times.items() if vehicle in current_vehicles_set}
    
    def reset(self):
        self.waiting_times = {}
