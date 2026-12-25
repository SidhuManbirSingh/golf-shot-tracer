import SwiftUI

// MiniSwift (https://miniswift.run/) compatible preview matching docs/ui-reference-v1.jpg.
// Clean light-editorial theme: matte gray paper, crisp black outlines, safety-orange accents.

struct ContentView: View {
    @State private var showModelSheet = false
    @State private var activeVersion = "1.0.0"

    private let paper = Color(red: 0.87, green: 0.87, blue: 0.87)
    private let ink = Color(red: 0.05, green: 0.05, blue: 0.05)
    private let safetyOrange = Color(red: 1.00, green: 0.48, blue: 0.00)

    var body: some View {
        ZStack {
            paper.ignoresSafeArea()

            VStack(spacing: 14) {
                // Header: GOLF SHOT / TRACER + outlined v1.0.0 pill
                VStack(alignment: .leading, spacing: -4) {
                    Text("GOLF SHOT")
                        .font(.system(size: 36, weight: .black))
                        .foregroundColor(ink)
                    HStack(spacing: 10) {
                        Text("TRACER")
                            .font(.system(size: 36, weight: .black))
                            .foregroundColor(ink)
                        Button("v\(activeVersion)") {
                            showModelSheet = true
                        }
                        .font(.caption.bold())
                        .foregroundColor(ink)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(ink, lineWidth: 1.8)
                        )
                        Spacer()
                    }
                }
                .frame(width: 340, alignment: .leading)

                // Outlined Shot Tracer Preview Card
                ZStack {
                    RoundedRectangle(cornerRadius: 20)
                        .fill(ink)
                    VStack(spacing: 0) {
                        Color(red: 0.72, green: 0.72, blue: 0.72)
                            .frame(height: 165)
                        Color(red: 0.06, green: 0.06, blue: 0.06)
                            .frame(height: 175)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 20))

                    Path { path in
                        path.move(to: CGPoint(x: 168, y: 292))
                        path.addQuadCurve(
                            to: CGPoint(x: 215, y: 122),
                            control: CGPoint(x: 185, y: 78)
                        )
                    }
                    .stroke(safetyOrange, lineWidth: 5)

                    Circle()
                        .stroke(safetyOrange, lineWidth: 4)
                        .frame(width: 24, height: 24)
                        .offset(x: 45, y: -48)

                    Rectangle().stroke(Color.white, lineWidth: 1.5).frame(width: 14, height: 14).offset(x: -2, y: 122)
                    Rectangle().stroke(Color.white, lineWidth: 1.5).frame(width: 14, height: 14).offset(x: 6, y: 32)
                    Rectangle().stroke(ink, lineWidth: 1.5).frame(width: 14, height: 14).offset(x: 18, y: -38)
                }
                .frame(width: 340, height: 340)
                .overlay(
                    RoundedRectangle(cornerRadius: 20)
                        .stroke(ink, lineWidth: 2.5)
                )

                // 4 Outlined Stat Pills
                HStack(spacing: 8) {
                    statPill("Carry", "~43m")
                    statPill("Flight", "1.03s")
                    statPill("Frames", "51 pts")
                    statPill("Model", "v\(activeVersion)")
                }
                .frame(width: 340)

                // Bottom Action Buttons
                HStack(spacing: 10) {
                    Button("Pick Video") {}
                        .font(.system(size: 16, weight: .bold))
                        .frame(width: 165, height: 48)
                        .background(safetyOrange)
                        .foregroundColor(ink)
                        .cornerRadius(14)

                    Button("Save / Share") {}
                        .font(.system(size: 16, weight: .bold))
                        .frame(width: 165, height: 48)
                        .background(paper)
                        .foregroundColor(ink)
                        .overlay(
                            RoundedRectangle(cornerRadius: 14)
                                .stroke(ink, lineWidth: 2)
                        )
                }
                .frame(width: 340)
            }
            .padding()
        }
        .sheet(isPresented: $showModelSheet) {
            VStack(spacing: 12) {
                Text("Model Manager").font(.headline)
                Text("Active: yolo26n_golfball v\(activeVersion)")
                Button("Done") { showModelSheet = false }
            }
            .padding()
        }
    }

    private func statPill(_ title: String, _ value: String) -> some View {
        VStack(spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundColor(ink.opacity(0.65))
            Text(value)
                .font(.subheadline.bold())
                .foregroundColor(ink)
        }
        .frame(width: 79, height: 54)
        .background(paper)
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(ink, lineWidth: 1.8)
        )
    }
}
