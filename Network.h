#include <vector>

using namespace std;

#ifndef NETWORK_H
#define NETWORK_H

class Network {
    private:
        vector<int> layers;
        int layers_num;
        vector<vector<double>> biases;
        vector<vector<vector<double>>> weights;

    public:
        Network();
        Network(vector<int> chosen_layers);
        void set_weights(const vector<vector<vector<double>>>& new_weights);
        vector<vector<vector<double>>> get_weights();
        void set_biases(const vector<vector<double>>& new_biases);
        vector<vector<double>> get_biases();
        double sigmoid(double z);
        vector<double> sigmoid_vector(vector<double> z_vector);
        double sigmoid_derivative(double z);
        vector<double> sigmoid_derivative_vector(vector<double> z_vector);
        vector<double> feed_forward(vector<double> input);
        vector<double> dot_product(const vector<vector<double>>& a, const vector<double>& b);
        vector<double> dot_product_bias(const vector<vector<double>>& a, const vector<double>& b, int j);
        void stochastic_gradient_descent(vector<pair<vector<double>,vector<double>>> training_data, int epochs, int mini_batch_size, double learning_rate);
        void update_mini_batch(const vector<pair<vector<double>,vector<double>>>& mini_batch, double learning_rate);
        pair<vector<vector<vector<double>>>,vector<vector<double>>> backprop(const vector<double>& input, const vector<double>& output);
        vector<double> cost_derivative(vector<double> network_output, const vector<double>& expected_output);
        vector<vector<double>> outer_product(const vector<double>& vector_1, const vector<double>& vector_2);
        vector<vector<double>> transpose(const vector<vector<double>>& v);
        int evaluate(const vector<pair<vector<double>,vector<double>>>& test_data);
        int argmax(const vector<double>& v);
};

#endif