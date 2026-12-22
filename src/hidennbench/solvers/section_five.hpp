// Symmetric pure bending about a shell edge. The two positive half-layers
// represent their negative mirrors. The midsurface contributes zero moment.
// This model still separates membrane and bending plastic histories.
#pragma once
struct FivePointBending {
    State quarter, surface;
    bool yielded=false;

    // Integral of z times the piecewise linear stress interpolant, z/t in
    // [-1/2,1/2]. Interior weight h*z, end weight h*(z-h/3)/2 for h=1/4.
    // See Forces and Moments Calculation, thickness quadrature, Eq. (1),
    // https://help.altair.com/hwsolvers/rad/topics/solvers/rad/theory_element_forces_moments_calc_r.htm
    double moment(const Flow &flow, double angle, double k, double scale, double limit,
                  double &elastic, double &dissip) {
        const double outer=angle*scale;
        if(!yielded) {
            const double axial=outer*flow.K;
            if(axial*axial*(1-flow.nu+flow.nu*flow.nu)<=flow.ys[0]*flow.ys[0]) {
                elastic+=.5*k*angle*angle;
                return k*angle;
            }
            yielded=true;
        }
        // z=t/4 and t/2. Scale work with each layer's moment coefficient
        // divided by d(strain)/d(angle) for energy conjugacy.
        auto pair=[&](State &state,double strain,double coefficient,double rate){
            double plastic_work=0, stored=0;
            V stress=flow.update(state,strain,0,0,plastic_work,stored);
            elastic+=stored*(coefficient/rate);
            dissip+=plastic_work*(coefficient/rate);
            return stress.x*coefficient;
        };
        const double first=pair(quarter,outer*.5,limit*.5,scale*.5);
        return first+pair(surface,outer,limit*(5./12.),scale);
    }
};
