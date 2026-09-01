#include <iostream>
#include <vector>
#include <fstream>
#include "Network.h"
#include "mnist-master/mnist-master/include/mnist/mnist_reader.hpp"

using namespace std;
using namespace mnist;

int main() {
    auto dataset = read_dataset<vector, vector, uint8_t, uint8_t>("/mnt/c/Users/tarus/Desktop/NeuralNetwork/mnist-master/mnist-master");
    
    cout << "Images: " << dataset.test_images.size() << endl;
    cout << "Labels: " << dataset.test_labels.size() << endl;
    
    vector<pair<vector<double>,vector<double>>> training_data; 
    Network net({784,50,50,10});

    
    vector<vector<double>> biases = net.get_biases();
    vector<vector<vector<double>>> weights = net.get_weights();

    vector<pair<vector<double>,vector<double>>> testing;
    for (int i = 0; i < 8000; i++) {
        vector<double> input;
        vector<double> output = {0,0,0,0,0,0,0,0,0,0};
        for (int j = 0; j < 784; j++) {
            input.push_back((dataset.training_images[i][j])/255.0);
        }
        output[dataset.training_labels[i]] = 1;
        training_data.push_back({input,output});
    }
    for (int i = 8000; i < 10000; i++) {
        vector<double> input_testing;
        vector<double> output_result = {0,0,0,0,0,0,0,0,0,0};
        for (int j = 0; j < 784; j++) {
            input_testing.push_back((dataset.test_images[i][j])/255.0);
        }
        output_result[dataset.test_labels[i]] = 1;
        testing.push_back({input_testing,output_result});
    }

    
    net.stochastic_gradient_descent(training_data,50,100,3.0);
    int result = net.evaluate(testing);
    cout << result << "/" << 2000 << endl;
    cout << (result*100)/2000 << "% " << endl;
  
    vector<vector<double>> trained_biases = net.get_biases();
    vector<vector<vector<double>>> trained_weights = net.get_weights();

    ofstream model_file("weights_and_biases.txt");
    
    if (!model_file.is_open()) {
        cerr << "Error: Could not open file to save model parameters!" << endl;
        return 1;
    }

    model_file << trained_biases.size() << "\n"; 

    for (size_t i = 0; i < trained_biases.size(); i++) {
        model_file << trained_biases[i].size() << "\n"; 
        for (size_t j = 0; j < trained_biases[i].size(); j++) {
            model_file << trained_biases[i][j] << " ";
        }
        model_file << "\n";
    }

    for (size_t i = 0; i < trained_weights.size(); i++) {
        model_file << trained_weights[i].size() << " " << trained_weights[i][0].size() << "\n";
        for (size_t j = 0; j < trained_weights[i].size(); j++) {
            for (size_t k = 0; k < trained_weights[i][j].size(); k++) {
                model_file << trained_weights[i][j][k] << " ";
            }
            model_file << "\n";
        }
    }

    model_file.close();
    cout << "Model parameters successfully saved to network_parameters.txt" << endl;

    return 0;
}