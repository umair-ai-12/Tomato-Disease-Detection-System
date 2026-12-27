                <div class="confidence-wrap">
                    <div class="confidence-circle"
                         style="background: conic-gradient(#00F58A {confidence_angle}deg, rgba(0,245,138,0.13) {confidence_angle}deg 360deg);">
                        <div class="confidence-value">{confidence:.2f}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="reason-title">💡 {T['reason']}</div>
                <div class="reason-card">{reason}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("🔄 " + T["new_image"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🍅 Tomato Disease Detection System<br>
        AI-Based Plant Disease Classification<br>
        Healthy Plants • Better Harvest • A Greener Future
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(f"Build: {APP_BUILD_ID}")
