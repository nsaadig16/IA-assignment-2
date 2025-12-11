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
        self.centroids = [[0.0]*numattr]*k # A list of centroids (list[float])
        self.count = [0]*k
    
    def add(self, i : int, attributes : List[float]):
        self.centroids[i] = list(map(lambda x,y : x+y, self.centroids[i], attributes))
        self.count[i] += 1
    
    def mean(self):
        new_centroids = []
        for centroid in self.centroids:
            c = map(lambda x,z : x/z, centroid, self.count)
            new_centroids.append(c)
        return [list(m) for m in new_centroids]

    def clean(self):
        self.centroids = [[0.0]*self.attr]*self.k
        self.count = [0]*self.k

class KMeans:
    def __init__(self, k: int = 4, distance: str = "euclidean", rng=Random(123456)):
        self.k = k
        self.distance = distance
        self.rng = rng

    def fit(self, observations):

        assert len(observations) > 0
        num_attr = len(observations[0]) - 1
       
        self.centroids_ = []
        self.distances_ = []
        self.X_assignments_ = []

        distance_fn = self._get_fn(self.distance) 
        cm = CentroidManager(self.k,num_attr)

        self.centroids_ = self._initialize_centroids(num_attr)
        prev_assignments = []
        

        ############ M A I N ### L O O P ################
        while True:

            # Computing the closest centroid to each point
            for o in observations:
                point = o[1:]
                closest, idx = None, -1
                for i, c in enumerate(self.centroids_):
                    distance = distance_fn(point,c)
                    if closest is None or distance < distance_fn(point,closest):
                        closest, idx = c, i
                self.X_assignments_.append(idx)
                self.distances_.append(distance)
            
            # Checking if the assignments have modified
            if self.X_assignments_ == prev_assignments:
                break
            else:
                prev_assignments = self.X_assignments_

            # Create the new centroids
            for assign, obs in zip(self.X_assignments_, observations):
                cm.add(assign,obs[1:]) 

            self.centroids_ = cm.mean()

            cm.clean()
        #################################################
        return self

    def get_sum_of_distances(self):
        centroids = [0]*self.k
        for d, a in zip(self.distances_, self.X_assignments_):
            centroids[a] += d
        return centroids

    def _initialize_centroids(self, num_attr : int):
        ctrs = []
        for _ in range(self.k):
            ctr = []
            for _ in range(num_attr):
                ctr.append(abs(self.rng.random()))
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

###############################################
#                 CLI Code                    #
###############################################


def main(args):
    # Set the random generator
    rng = Random(args.seed)

    # Load the dataset
    dataset = read_csv(args.dataset,skip_headers=True)

    # Instantiate KMeans
    kmeans = KMeans(k=args.k, distance=args.distance, rng=rng)

    # Train the clustering model
    kmeans.fit(dataset)
    
    # Print some metrics+
    print("[bold]Distances:[/]", kmeans.distances_) #TODO: Comprovar si esto es así
    print("[bold]Sum of distances:[/]", kmeans.get_sum_of_distances())
    print("[bold]Centroid positions:[/]", kmeans.centroids_)
    print("[bold]Centroids assignments:[/]", kmeans.X_assignments_)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", type=str, help="Path to the CSV file containing the dataset."
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Value for the 'k' parameter of KMeans."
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
