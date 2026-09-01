#include "Network.h"
#include <vector>
#include <iostream>

using namespace std;

int main() {

    // Testing the feedforward function
    Network net({1,4,4});
    
    // Input weights initialised to zero
    vector<vector<vector<double>>> input_weights = {{{0},{0},{0},{0}},{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}};
    net.set_weights(input_weights);
    
    vector<vector<double>> input_biases = {{1,2,3,4},{1,2,3,4}};
    net.set_biases(input_biases);
    
    vector<vector<double>> biases = net.get_biases();
    vector<vector<vector<double>>> weights = net.get_weights();
    cout << "biases: ";
    for (int i = 0; i < biases.size(); i++) {
        cout << "[ ";
        for (int j = 0; j < biases[i].size(); j++) {
            cout << biases[i][j] << " ";
        }
        cout << "]";
        cout << endl;
    }
    cout << endl;

    cout << "weights: ";
    for (int i = 0; i < weights.size(); i++) {
        for (int j = 0; j < weights[i].size(); j++) {
            cout << "[ ";
            for (int k = 0; k < weights[i][j].size(); k++) {
                cout << weights[i][j][k] << " ";
            }
            cout << "]";
        }
        cout << endl;
    }
    cout << endl;
    
    vector<double> result = net.feed_forward({1});
    

    for (double i : result) {
        cout << i << " ";
    }

    cout << endl;

    return 0;

}