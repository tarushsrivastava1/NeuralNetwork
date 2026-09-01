#include "Network.h"
#include <vector>
#include <iostream>

using namespace std;

int main() {

    // Testing the Gaussian Distribution
    vector<int> layers = {3,2,1};
    Network net(layers);

    vector<vector<double>> biases = net.get_biases();
    vector<vector<vector<double>>> weights = net.get_weights();

    cout << "biases: ";
    for (int i = 0; i < biases.size(); i++) {
        for (int j = 0; j < biases[i].size(); j++) {
            cout << biases[i][j] << " ";
        }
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
            cout << " ]";
        }
        cout << endl;
    }
    cout << endl;
    
    return 0;

}