from graph.graphs import create_graphs
from data.tensorflow_analyze import difference_beetwen_epochs, last_mean_error, first_mean_error

def main():
    create_graphs()
    print("TensorFlow data:")
    print(f"Difference beetwen epochs: {difference_beetwen_epochs}")
    print(f"First mean error: {first_mean_error}")
    print(f"Last mean error: {last_mean_error}")

if __name__ == "__main__":
    main()