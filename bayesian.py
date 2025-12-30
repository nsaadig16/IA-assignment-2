from __future__ import annotations
import argparse
import re
from utils import read_sms, split_observations_and_labels
from random import Random
from rich import print as richprint
from rich.console import Console
from rich.table import Table


def tokenize_sms(message : str):
    message = message.strip()
    features = []
    if "$" in message:
        features.append("TAG:HAS_DOLLAR_SYMBOL")
    if re.match(r'^(\+\d{1,2}\s)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}$',message):
        features.append("TAG:HAS_PHONE_NUMBER")
    if re.search(r'https?://|www\.', message):
        features.append("TAG:HAS_URL")
    if any(s.isupper() for s in message.split()):
        features.append("TAG:HAS_CAPS")
    message = message.lower()
    tokens = re.findall(r"\b\w+|\$+\b",message)
    tokens.extend(features)
    return tokens
class MultinomialNaiveBayesClassifier:
    def __init__(self, assumed_probability=1, weight=1, threshold=2, debug=False, quiet=False):
        self.assumed_probability = assumed_probability
        self.weight = weight
        self.threshold = threshold
        self.debug = debug
        self.quiet = quiet

    def fit(self, observations, labels):
        spam_docs, ham_docs = 0, 0
        self.spam_f_count, self.ham_f_count = {}, {}

        for observation, label in zip(observations, labels):
            if label == 'spam':
                spam_docs += 1
            else:
                ham_docs += 1
                
            for feature in observation:
                if label == "spam":
                    self.spam_f_count[feature] = (
                        self.spam_f_count.get(feature, 0) + 1
                    )
                else:
                    self.ham_f_count[feature] = self.ham_f_count.get(feature, 0) + 1
        
        self.spam_features = sum(self.spam_f_count.values())
        self.ham_features = sum(self.ham_f_count.values())
        self.prior_prob_spam = spam_docs / (spam_docs + ham_docs)
        self.prior_prob_ham = ham_docs / (spam_docs + ham_docs)
        return self
    
    def predict(self, observations):
        predicted = []
        for doc in observations:
            spam_probability = self.prior_prob_spam * self.doc_given_spam(doc)
            ham_probability = self.prior_prob_ham * self.doc_given_ham(doc)
            # TODO: Implement threshold
            if ham_probability >= spam_probability:
                predicted.append("ham")
            else:
                predicted.append("spam")
        return predicted

    def doc_given_spam(self, document):
        prob = 1
        for feature in document:
            prob *= self._weighted_f_given_spam(feature)
        return prob
    
    def doc_given_ham(self, document):
        prob = 1
        for feature in document:
            prob *= self._weighted_f_given_ham(feature)
        return prob
    
    def _weighted_f_given_spam(self, feature):
        numer = (self.weight * self.assumed_probability) + (self._count(feature) * self._f_given_spam(feature))
        denom = self._count(feature) + self.weight
        return numer / denom
    
    def _f_given_spam(self, feature):
        return self.spam_f_count.get(feature, 0) / self.spam_features

    def _weighted_f_given_ham(self, feature):
        numer = (self.weight * self.assumed_probability) + (self._count(feature) * self._f_given_ham(feature))
        denom = self._count(feature) + self.weight
        return numer / denom
    
    def _f_given_ham(self, feature):
        return self.ham_f_count.get(feature, 0) / self.ham_features
    
    def _count(self, feature):
        return self.spam_f_count.get(feature, 0) + self.ham_f_count.get(feature, 0)

    def score(self, data, labels) -> float:
        predicted = self.predict(data)
        correct = sum(
            1 if pred == expected else 0 for pred, expected in zip(predicted, labels)
        )
        return correct / len(data)

    def print_results(self, predicted: list[str], labels: list[str], score: float):
        if self.quiet:
            print(score)
            return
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
        quiet=args.quiet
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
    parser.add_argument("--quiet","-q",action="store_true", help="Only show the score.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
