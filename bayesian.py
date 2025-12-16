from __future__ import annotations
import argparse
from utils import read_sms, split_observations_and_labels
from random import Random
from rich import print


def tokenize_sms(message):
    """YOUR CODE HERE"""
    # NOTE: Improve this?
    return message.strip().split()


class MultinomialNaiveBayesClassifier:
    def __init__(self, assumed_probability=1, weight=1):
        self.assumed_probability = assumed_probability
        self.weight = weight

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
                    spam_features_count[feature] = (
                        spam_features_count.get(feature, 0) + 1
                    )
                features_count[feature] = features_count.get(feature, 0) + 1

        self.docs, self.spam_docs, self.spam_features = docs, spam_docs, spam_features
        self.spam_features_count, self.features_count = (
            spam_features_count,
            features_count,
        )
        return self

    def predict(self, observations):
        predicted = []
        for document in observations:
            prob = self._doc_given_spam(document)
            # TODO: Implement threshold
            if prob > 1 or prob < 0:
                raise ValueError(f"Probability is {prob}")
            if prob <= 0.5:
                predicted.append("ham")
            else:
                predicted.append("spam")
        return predicted

    def score(self, data, labels) -> float:
        predicted = self.predict(data)
        correct = sum(
            1 if pred == expected else 0 for pred, expected in zip(predicted, labels)
        )
        return correct / len(data)

    def _feature_given_spam(self, feature: str):
        return self.spam_features_count.get(feature, 0) / self.spam_features

    def _weighted_feature_given_spam(self, feature):
        numer = self.weight * self.assumed_probability + self.features_count.get(
            feature, 0
        ) * self._feature_given_spam(feature)
        denom = self.features_count.get(feature, 0) + self.weight
        return numer / denom

    def _doc_given_spam(self, document: list[str]) -> float:
        prob = 1
        for feature in document:
            prob *= self._weighted_feature_given_spam(feature)
        return prob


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
    pairs = list(zip(messages, labels))
    rng.shuffle(pairs)
    split_idx = int(len(pairs) * args.test_ratio)
    train_pairs = pairs[split_idx:]
    test_pairs = pairs[:split_idx]
    train_messages, train_labels, test_messages, test_labels = [], [], [], []
    for pair in train_pairs:
        train_messages.append(pair[0])
        train_labels.append(pair[1])
    for pair in test_pairs:
        test_messages.append(pair[0])
        test_labels.append(pair[1])

    # Instantiate the decision tree classifier
    mnb = MultinomialNaiveBayesClassifier()

    # Train the classifier using the training data
    mnb = mnb.fit(train_messages, train_labels)

    # Predict over the test set
    predicted = mnb.predict(test_messages)

    total_spam, total_ham = 0, 0
    correct_spam, correct_ham = 0, 0

    for predicted, expected in zip(predicted, test_labels):
        if predicted == expected:
            color = "green"
        else:
            color = "red"

        match expected, predicted:
            case "spam", "spam":
                total_spam += 1
                correct_spam += 1
            case "spam", "ham":
                total_spam += 1
            case "ham", "ham":
                total_ham += 1
                correct_ham += 1
            case "ham", "spam":
                total_ham += 1
            case _:
                raise ValueError("Wrong values")

        print(f"Expected: {expected}\tPredicted: [bold {color}] {predicted}[/]")
    
    correct_total = correct_ham + correct_spam
    total = total_spam + total_ham 
    incorrect_total = total - correct_total
    
    # Evaluate these predictions using the accuracy score and print the information
    score = mnb.score(test_messages, test_labels)
    print("[dim]=======================[/]")
    print(
        f"[bold yellow]Spam\t\tTotal:[blue]{total_spam}[/blue]\tCorrect:[green]{correct_spam}[/green]\tIncorrect:[red]{total_spam - correct_spam}\n[purple]Spam accuracy score: [blue]{correct_spam/total_spam * 100}%[/]\n"
    ) 
    print(
        f"[bold yellow]Ham\t\tTotal:[blue]{total_ham}[/blue]\tCorrect:[green]{correct_ham}[/green]\tIncorrect:[red]{total_ham - correct_ham}\n[purple]Ham accuracy score: [blue]{correct_ham / total_ham * 100}%[/]\n"
    )
    print(f"[bold yellow]Total correct: [green]{correct_total}/{total}\t[yellow]Total incorrect: [red]{incorrect_total}/{total}")
    print(f"[bold yellow]Score: [blue]{score*100}%[/]")
    print("[dim]=======================[/]")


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
        "--weight",
        type=int,
        default=1,
        help="Value for the 'weight' parameter.",
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.3, help="Ratio for the test set split."
    )
    parser.add_argument("--seed", type=int, default=123456, help="RNG Seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
