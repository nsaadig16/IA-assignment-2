import argparse
from math import sqrt
from random import Random
from utils import read_csv
from typing import List
from rich import print

class CentroidManager:
   
    def __init__(self, k : int, numattr : int) -> None:
        self.k = k
        self.attr = numattr
        self.centroids = [[0.0]*numattr for _ in range(k)]
        self.count = [0]*k
    
    def add(self, i : int, attributes : List[float]):
        self.centroids[i] = list(map(lambda x,y : x+y, self.centroids[i], attributes))
        self.count[i] += 1
        
    def mean(self):
        new_centroids = []
        for i, centroid in enumerate(self.centroids):
            if self.count[i] > 0:
                c = [x / self.count[i] for x in centroid]
            else:
                c = centroid
            new_centroids.append(c)
        return new_centroids

    def clean(self):
        self.centroids = [[0.0]*self.attr for _ in range(self.k)]  # ← Aquí también
        self.count = [0]*self.k

class KMeans:
    def __init__(self, k: int = 4, n_restarts : int = 1 , distance: str = "euclidean", rng=Random(123456), debug: int = 0):
        self.k = k
        self.n_restarts = n_restarts
        self.distance = distance
        self.rng = rng
        self.debug = debug

    def fit(self, observations):
        assert len(observations) > 0
        self.log("[green bold]===DEBUG MODE ENABLED===[/]")
        num_attr = len(observations[0]) - 1

        self.best_sum_ = float('inf')
        self.centroids_ = []
        self.distances_ = []
        self.X_assignments_ = []
        for n in range(self.n_restarts):  

            self.log(f"[bright_red bold]Restart {n+1}[/]")
            self.distances = []
            self.X_assignments = []

            distance_fn = self._get_fn(self.distance) 
            cm = CentroidManager(self.k,num_attr)

            self.centroids = self._initialize_centroids(num_attr)
            prev_assignments = []
            iteration = 1

            ############ M A I N ### L O O P ################
            while True:
                self.log(f"[bright_magenta bold]\tIteration {iteration}[/]")
                # Compute the closest centroid to each point
                for o in observations:
                    point = o[1:]
                    closest, idx = None, -1
                    for i, c in enumerate(self.centroids):
                        distance = distance_fn(point,c)
                        if closest is None or distance < distance_fn(point,closest):
                            closest, idx = c, i
                    self.X_assignments.append(idx)
                    self.distances.append(distance)
                
                self.sum_distances = sum(self.distances)

                # Debug
                self.log(f"\t\t[yellow bold]Centroids:\n[/]{self.centroids}", lvl=1)
                self.log(f"\t\t[yellow bold]Distances:\n[/]{self.distances}", lvl=0)
                self.log(
                    f"\t\t[yellow bold]Assignments:\n[/]{self.X_assignments}", lvl=1
                )
                self.log(
                    f"\t\t[yellow bold]Sum of the distances:[/]{format(self.sum_distances, '.2f')}"
                )

                # Check if the assignments have modified
                if self.X_assignments == prev_assignments:
                    self.n = n
                    break
                else:
                    prev_assignments = self.X_assignments
                    self.distances = []

                # Create the new centroids
                for assign, obs in zip(self.X_assignments, observations):
                    cm.add(assign,obs[1:]) 

                self.centroids = cm.mean()
                cm.clean()
                iteration += 1
            #################################################

            if self.sum_distances < self.best_sum_: #? Check which of the assignments has to get
                self.centroids_ = self.centroids
                self.distances_ = self.distances
                self.X_assignments_ = self.X_assignments
                self.best_sum_ = self.sum_distances
                self.n_ = self.n
            self.log(
                f"\t\t[bright_green bold]Best sum of the distances at restart [yellow]{n + 1}[bright_green]: [blue]{format(self.best_sum_, '.2f')}"
            )
        return self

    def _initialize_centroids(self, num_attr : int):
        ctrs = []
        for _ in range(self.k):
            ctr = []
            for _ in range(num_attr):
                ctr.append(
                    abs(self.rng.random())
                ) #TODO: Check max range of random num
            ctrs.append(ctr)
        return ctrs
    
    def _get_fn(self, distance : str):
        if distance == "euclidean":
            return self._euclidean
        else:
            return self._squared_euclidean

    def _euclidean(self, point1 : List[float], point2 : List[float]) -> float:
        return sqrt(self._squared_euclidean(point1,point2))
    
    def _squared_euclidean(self, point1 : List[float], point2 : List[float]) -> float:
        return sum((a-b)**2 for a,b in zip(point1, point2))
    
    def log(self, msg: str, lvl: int = 0):
        if self.debug > lvl:
            print(msg)

###############################################
#                 CLI Code                    #
###############################################


def main(args):
    # Set the random generator
    rng = Random(args.seed)

    # Load the dataset
    dataset = read_csv(args.dataset,skip_headers=True)

    # Instantiate KMeans
    kmeans = KMeans(k=args.k, n_restarts=args.n_restarts, distance=args.distance, rng=rng, debug=args.debug_level)

    # Train the clustering model
    kmeans.fit(dataset)
    
    # Print some metrics+
    print(f"[bold underline]Best clustering out of {args.n_restarts} restarts: [bold green]{kmeans.n_}[/]")
    print("[bold]Distances:[/]", repr([format(i,".2f") for i in kmeans.distances_]))
    print("[bold]Sum of distances:[/]", format(kmeans.best_sum_,".2f"))
    for i in range(args.k):
        print(f"[bold]Centroid {i+1} position:[/]", repr([format(i,".2f") for i in kmeans.centroids_[i]]))
    print("[bold]Centroids assignments:[/]", repr(kmeans.X_assignments_))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", type=str, help="Path to the CSV file containing the dataset."
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Value for the 'k' parameter of KMeans."
    )
    parser.add_argument(
        "--n-restarts", type=int, default=1, help ="Number of restarts to find the minimum sum of distances."
    )
    parser.add_argument(
        "--debug-level", type=int, default=0, help="Set debug level [0, 1]"
    )
    parser.add_argument(
        "--distance",
        type=str,
        choices=["euclidean", "squared-euclidean"],
        default="euclidean",
        help="Distance metric used by KMeans.",
    )
    parser.add_argument("--seed", type=int, default=123456, help="RNG Seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
