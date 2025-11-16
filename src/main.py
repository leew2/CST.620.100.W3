from preprocess import prepare_data
from model import train_model

def main():
    train, test, classes = prepare_data()
    train_model(train, test, num_epochs=5)
    pass




if __name__ == '__main__':
    main()
    print('Process completed.')