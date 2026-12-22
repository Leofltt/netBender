#pragma once

#include <JuceHeader.h>
#include "bending/LatentTerrainEngine.h"

#include <functional>

/**
 * Right-hand LATENT tab inspector for fast SAME-S-only latent terrain re-decoding
 * (`SamplerEngine::request_redecode_slot`).
 */
class SamplerLatentPanel final : public juce::Component {
public:
    explicit SamplerLatentPanel(LatentTerrainEngine& latent_terrain);

    std::function<void()> on_latent_changed;

    auto paint(juce::Graphics& g) -> void override;
    auto resized() -> void override;

private:
    class XYPad final : public juce::Component {
    public:
        std::function<void(float, float)> on_changed;
        std::function<void()> on_drag_end;

        auto set_xy(float x, float y) -> void;
        auto paint(juce::Graphics& g) -> void override;
        auto mouseDown(const juce::MouseEvent& e) -> void override;
        auto mouseDrag(const juce::MouseEvent& e) -> void override;
        auto mouseUp(const juce::MouseEvent& e) -> void override;

    private:
        auto update_from_event(const juce::MouseEvent& e) -> void;
        float m_x{0.0f};
        float m_y{0.0f};
    };

    auto push_to_engine(bool trigger_redecode) -> void;
    auto reset_all() -> void;

    LatentTerrainEngine& m_terrain;

    juce::ToggleButton m_enable_toggle{"LATENT ON"};
    juce::TextButton m_reset_button{"RESET"};
    XYPad m_xy_pad;

    juce::Label m_mode_label{"", "MODE"};
    juce::ComboBox m_mode_combo;
    juce::Label m_depth_label{"", "DEPTH"};
    juce::Slider m_depth_slider;
    juce::Label m_slew_label{"", "SLEW"};
    juce::Slider m_slew_slider;
};
