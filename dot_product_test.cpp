#include "Network.h"
#include <vector>
#include <iostream>

using namespace std;

int main() {

    // Testing the dot product
    vector<vector<double>> a = {{1,2,3},{1,2,3},{1,2,3}};
    vector<double> b = {2, 3, 4};

    Network net;

    vector<double> c = net.dot_product(a,b);

    for (int i = 0; i < c.size(); i++) {
        cout << c[i] << " ";
    }

    cout << endl;

    return 0;
}