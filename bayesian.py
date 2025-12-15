from __future__ import annotations
import argparse
from utils import read_sms, split_observations_and_labels
from random import Random


def tokenize_sms(message):
    """YOUR CODE HERE"""
    # NOTE: Improve this?
    return message.strip().split()

class MultinomialNaiveBayesClassifier:
    def __init__(self, assumed_probability=1):
        self.assumed_probability = assumed_probability

    def fit(self, observations, labels):
        docs, spam_docs, spam_features = 0, 0, 0
        spam_features_count = dict()
        features_count = dict()

        for obs, label in zip(observations, labels):
            if label == "spam":
                spam_docs += 1
            docs += 1

            for feature in obs:
                if label == "spam":
                    spam_features += 1
                    spam_features_count[feature] = spam_features_count.get(feature, 0) + 1
                features_count[feature] = features_count.get(feature, 0) + 1
        
        self.docs, self.spam_docs, self.spam_features = docs, spam_docs, spam_features
        self.spam_features_count, self.features_count = spam_features_count, features_count
        return self

    def predict(self, observations):
        """YOUR CODE HERE"""
        raise NotImplementedError("TODO")

    def score(self, data, labels) -> float:
        predicted = self.predict(data)
        correct = sum(
            1 if pred == expected else 0 for pred, expected in zip(predicted, labels)
        )
        return correct / len(data)


###############################################
#                 CLI Code                    #
###############################################


def main(args):
    # Set the random generator
    rng = Random(args.seed)

    # Load the dataset
    messages, labels = read_sms(args.dataset)

    # Tokenize the messages
    messages = [tokenize_sms(msg) for msg in messages]

    # Split the dataset into training and test sets
    # NOTE: consider args.test_ratio and args.seed
    pairs = list(zip(messages,labels))
    rng.shuffle(pairs)
    split_idx = int(len(pairs) * args.test_ratio)
    train_pairs = pairs[split_idx:]
    test_pairs = pairs[:split_idx]
    train_messages, train_labels, test_messages, test_labels = [],[],[],[]
    for pair in train_pairs:
        train_messages.append(pair[0])
        train_labels.append(pair[1])
    for pair in test_pairs:
        test_messages.append(pair[0])
        test_labels.append(pair[1])

    # Instantiate the decision tree classifier
    mnb = MultinomialNaiveBayesClassifier()

    # Train the classifier using the training data
    mnb = mnb.fit(train_messages,train_labels)

    # Predict over the test set
    mnb.predict(test_messages)

    # Evaluate these predictions using the accuracy score and print the information
    mnb.score(test_messages, test_labels)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", type=str, help="Path to the CSV file containing the dataset."
    )
    parser.add_argument(
        "--assumed_probability",
        type=int,
        default=1,
        help="Value for the 'assumed_probability' parameter.",
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.3, help="Ratio for the test set split."
    )
    parser.add_argument("--seed", type=int, default=123456, help="RNG Seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
