"""CLI entry point for the Probabilistic Reasoning Toolkit."""

from markov_chain import WeatherMarkovChain
from naive_bayes import compute_probability, load_play_tennis_dataset, naive_bayes_classify


def main() -> None:
    df = load_play_tennis_dataset()

    print("=== 1. Empirical & Conditional Probabilities (Play-Tennis) ===")
    print(f"  P(Play=Yes) = {compute_probability(df, 'Play', 'Yes'):.4f}")
    print(f"  P(Play=No)  = {compute_probability(df, 'Play', 'No'):.4f}")
    print(f"  P(Outlook=Sunny | Play=No)  = {compute_probability(df, 'Outlook', 'Sunny', 'Play', 'No'):.4f}")
    print(f"  P(Humidity=High | Play=Yes) = {compute_probability(df, 'Humidity', 'High', 'Play', 'Yes'):.4f}\n")

    print("=== 2. Naive Bayes Classification ===")
    new_day = {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
    probs, prediction = naive_bayes_classify(df, new_day)
    print(f"  Query: {new_day}")
    print(f"  Posteriors: P(Yes)={probs['Yes']:.4f}, P(No)={probs['No']:.4f} -> Prediction: {prediction}")

    unseen_day = {"Outlook": "Foggy", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
    smooth_probs, smooth_pred = naive_bayes_classify(df, unseen_day, laplace_alpha=1.0)
    print(f"  Unseen feature query (Laplace alpha=1.0): {unseen_day}")
    print(f"  Posteriors: P(Yes)={smooth_probs['Yes']:.4f}, P(No)={smooth_probs['No']:.4f} -> Prediction: {smooth_pred}\n")

    print("=== 3. Markov Chain Weather Forecasting ===")
    mc = WeatherMarkovChain()
    print("  Tomorrow given Sunny:", {k: f"{v:.1%}" for k, v in mc.predict_distribution("Sunny", 1).items()})
    print("  In 2 days given Rainy:", {k: f"{v:.2%}" for k, v in mc.predict_distribution("Rainy", 2).items()})
    print("  In 10 days given Rainy:", {k: f"{v:.2%}" for k, v in mc.predict_distribution("Rainy", 10).items()})
    path, counts = mc.simulate("Cloudy", days=10, seed=42)
    print(f"  10-day trajectory from Cloudy: {' -> '.join(path)}")
    print(f"  State counts: {counts}")


if __name__ == "__main__":
    main()
