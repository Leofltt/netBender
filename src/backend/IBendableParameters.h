#pragma once

#include <cstdint>
#include <string>
#include <vector>

/**
 * Minimal runtime-agnostic interface for introspecting and mutating bendable neural network
 * parameters (`IBackend` audio codecs and `ISamplerBackend` generative SA3 components).
 */
class IBendableParameters {
public:
    virtual ~IBendableParameters() = default;

    [[nodiscard]] virtual auto get_available_layers() -> std::vector<std::string> = 0;
    [[nodiscard]] virtual auto get_layer_weights(std::string layer_name) -> std::vector<float> = 0;
    [[nodiscard]] virtual auto get_original_layer_weights(std::string layer_name)
        -> std::vector<float> = 0;
    [[nodiscard]] virtual auto get_layer_shape(std::string layer_name) -> std::vector<int64_t> = 0;
    virtual auto set_layer_weights(std::string layer_name, const std::vector<float>& weights)
        -> void = 0;
    virtual auto reset_layer_weights(std::string layer_name) -> void = 0;
    virtual auto reset_all_layer_weights() -> void = 0;
    virtual auto reset_all_weights() -> void { reset_all_layer_weights(); }
};
