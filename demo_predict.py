"""
The simplest possible demonstration of "give the trained model data,
get a prediction back" -- no HTTP, no curl, no JSON to write by hand.
Uses the exact same predict_from_data_dir() function as the API and
the frontend -- this script just prints its result instead of serving
it over HTTP.

Usage:
    python train_and_save.py      # once, if you haven't already
    python demo_predict.py        # run this any time after
"""

from predictor import predict_from_data_dir


def main():
    print("Loading the trained model and your data/*.csv files...\n")
    result = predict_from_data_dir()

    print("=" * 55)
    print(f"  Last known date:      {result['last_known_date']}")
    print(f"  Last known price:     ${result['last_known_price']:,.2f}")
    print(f"  Predicted next price: ${result['predicted_price']:,.2f}")
    print(f"  Predicted change:     {result['predicted_return_pct']:+.2f}%")
    print(f"  Model used:           {result['model_used']}")
    print("=" * 55)
    print(
        "\nThis is exactly what the API's /predict/latest endpoint "
        "returns as JSON, and what the frontend's button displays -- "
        "all three call the same function in predictor.py."
    )


if __name__ == "__main__":
    main()
