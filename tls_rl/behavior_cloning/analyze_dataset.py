import pickle


def analyze_dataset(dataset_path: str):
    # load the dataset
    with open(dataset_path, 'rb') as f:
        data = pickle.load(f)

    # print the keys
    print(data.keys())


if __name__ == '__main__':
    analyze_dataset(dataset_path='behavior_cloning/datasets/prediciton_test_feature_feature_20250515_102831/recording.pkl')