from __future__ import annotations
import argparse
from utils import read_sms, split_observations_and_labels
from random import Random
from rich import print as richprint
from rich.console import Console
from rich.table import Table


def tokenize_sms(message):
    tokenize_fn = tokenize_normalised
    return tokenize_fn(message)

def tokenize_normalpha_long(message):
    words = tokenize_by_alpha(message)
    normalised = tokenize_normalised(" ".join(words))
    return tokenize_by_long_words(" ".join(normalised))

def tokenize_normalised(message):
    words = tokenize_by_words(message)
    return [w.lower() for w in words]

def tokenize_by_alpha(message):
    words = tokenize_by_words(message)
    return [w for w in words if w.isalpha()]

def tokenize_every_2(message):
    words = tokenize_by_words(message)
    features = []
    if len(words) & 1 != 0:
        features.append(words.pop(0))
    while words:
        w1 = words.pop(0)
        w2 = words.pop(0)
        features.append(f"{w1} {w2}")
    return features

def tokenize_by_long_words(message):
    words = tokenize_by_words(message)
    return [w for w in words if len(w) > 1]

def tokenize_by_words(message):
    return message.strip().split()


class MultinomialNaiveBayesClassifier:
    def __init__(self, assumed_probability=1, weight=1, threshold=2, debug=False):
        self.assumed_probability = assumed_probability
        self.weight = weight
        self.threshold = threshold
        self.debug = debug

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
            spam_prob = self._doc_given_spam(document)
            ham_prob = 1 - spam_prob
            # NOTE: If the threshold is not reached, we classify it as 'ham'
            if ham_prob == 0:
                predicted.append('spam')
            elif spam_prob / ham_prob >= self.threshold:
                predicted.append('spam')
            else:
                predicted.append('ham')
        return predicted

    def score(self, data, labels) -> float:
        predicted = self.predict(data)
        correct = sum(
            1 if pred == expected else 0 for pred, expected in zip(predicted, labels)
        )
        return correct / len(data)

    def print_results(self, predicted: list[str], labels: list[str], score: float):
        total = {"spam": 0, "ham": 0}
        correct = {"spam": 0, "ham": 0}
        console = Console()
        debug_t = Table(title="Debugging", title_style="bold")
        debug_t.add_column("Expected", justify="center")
        debug_t.add_column("Predicted", justify="center")

        for expect, predict in zip(labels, predicted):
            total[expect] += 1
            if expect == predict:
                correct[expect] += 1
                color = "[green]"
            else:
                color = "[red]"
            debug_t.add_row(expect, f"{color}{predict}")
        if self.debug:
            console.print(debug_t)
        total_sum = sum(total.values())
        correct_sum = sum(correct.values())

        table = Table(title="Results", title_style="bold")

        table.add_column("Classes", justify="center")
        table.add_column("Total", justify="right")
        table.add_column("Correct", justify="right", style="bright_green")
        table.add_column("Wrong", justify="right", style="bright_red")

        table.add_row(
            "Spam",
            str(total["spam"]),
            str(correct["spam"]),
            str(total["spam"] - correct["spam"]),
        )
        table.add_row(
            "Ham",
            str(total["ham"]),
            str(correct["ham"]),
            str(total["ham"] - correct["ham"]),
        )
        table.add_section()
        table.add_row(
            "Total", 
            str(total_sum), 
            str(correct_sum), 
            str(total_sum - correct_sum)
        )

        console.print(table)
        richprint(
            f"[bright_blue]\tScore: [{'green' if score > 0.75 else 'red'}]{score * 100:.2f}%"
        )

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
    messages = [tokenize_sms(msg) for msg in messages] #TODO: Revise tokenizer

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
    mnb = MultinomialNaiveBayesClassifier(
        assumed_probability=args.assumed_probability,
        weight=args.weight,
        threshold=args.threshold,
        debug=args.debug,
    )

    # Train the classifier using the training data
    mnb = mnb.fit(train_messages, train_labels)

    # Predict over the test set
    predicted = mnb.predict(test_messages)

    # Evaluate these predictions using the accuracy score and print the information
    score = mnb.score(test_messages, test_labels)

    mnb.print_results(predicted, test_labels, score)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", type=str, help="Path to the CSV file containing the dataset."
    )
    parser.add_argument( #TODO: Revise assumed_probability #? Should be a float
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
    parser.add_argument("--debug", action="store_true", help="Enable debug logs")
    parser.add_argument("--seed", type=int, default=123456, help="RNG Seed.")
    parser.add_argument("--threshold", type=float, default=1, help="Threshold for the classification.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
