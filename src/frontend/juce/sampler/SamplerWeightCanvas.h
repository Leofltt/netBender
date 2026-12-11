#pragma once

#include <JuceHeader.h>
#include "IBendableParameters.h"
#include "bending/BendingManager.h"

#include <functional>
#include <string>
#include <vector>

/**
 * Full-center 1D weight curve display and click-drag editor for SA3 transformer
 * (`dit.*` / `prompt.*`) delegate weights.
 */
class SamplerWeightCanvas final : public juce::Component {
public:
    SamplerWeightCanvas(IBendableParameters* params, BendingManager& bending_manager);

    std::function<void(const std::string& layer_name)> on_weights_edited;

    auto set_active_layer(const std::string& layer_name) -> void;
    [[nodiscard]] auto get_active_layer() const -> const std::string& { return m_active_layer; }

    auto paint(juce::Graphics& g) -> void override;
    auto mouseDown(const juce::MouseEvent& e) -> void override;
    auto mouseDrag(const juce::MouseEvent& e) -> void override;
    auto mouseUp(const juce::MouseEvent& e) -> void override;

private:
    auto draw_at_position(const juce::MouseEvent& e) -> void;

    IBendableParameters* m_params{nullptr};
    BendingManager& m_bending;
    std::string m_active_layer;
    std::vector<float> m_baseline_weights;
    std::vector<float> m_live_weights;
    std::vector<int64_t> m_shape;
    float m_min_val{-1.0f};
    float m_max_val{1.0f};
    bool m_is_dragging{false};
    int m_last_drag_idx{-1};
    float m_last_drag_val{0.0f};
};
